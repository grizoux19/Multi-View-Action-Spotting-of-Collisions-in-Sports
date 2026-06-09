"""
File containing the main model.
"""

#Standard imports
import torch
from torch import nn
import timm
import torchvision.transforms as T
from contextlib import nullcontext
from tqdm import tqdm
import random
import torch.nn.functional as F
import math

import numpy as np
import os
from PIL import Image
import json


#Local imports
from model.modules import BaseRGBModel, EDSGPMIXERLayers, FCLayers, FC2Layers, step, process_prediction, process_double_head, process_labels
from model.shift import make_temporal_shift

class TDEEDModel(BaseRGBModel):

    class Impl(nn.Module):

        def __init__(self, args = None):
            super().__init__()
            self._modality = args.modality
            assert self._modality == 'rgb', 'Only RGB supported for now'
            in_channels = {'rgb': 3}[self._modality]
            self._temp_arch = args.temporal_arch
            assert self._temp_arch in ['ed_sgp_mixer'], 'Only ed_sgp_mixer supported for now'
            self._radi_displacement = args.radi_displacement
            self._feature_arch = args.feature_arch
            assert 'rny' in self._feature_arch, 'Only rny supported for now'
            self._double_head = False

            if self._feature_arch.startswith(('rny002', 'rny008')):
                features = timm.create_model({
                    'rny002': 'regnety_002',
                    'rny008': 'regnety_008',
                }[self._feature_arch.rsplit('_', 1)[0]], pretrained=True)
                feat_dim = features.head.fc.in_features

                # Remove final classification layer
                features.head.fc = nn.Identity()
                self._d = feat_dim

            else:
                raise NotImplementedError(args._feature_arch)

            # Add Temporal Shift Modules
            self._require_clip_len = -1
            if self._feature_arch.endswith('_gsm'):
                make_temporal_shift(features, args.clip_len, mode='gsm')
                self._require_clip_len = args.clip_len
            elif self._feature_arch.endswith('_gsf'):
                make_temporal_shift(features, args.clip_len, mode='gsf')
                self._require_clip_len = args.clip_len

            self._features = features
            self._feat_dim = self._d
            feat_dim = self._d

            num_heads = 8

            self._cross_attention_ref2aux = nn.MultiheadAttention(self._d, num_heads=num_heads, batch_first=True)
            self._cross_attention_aux2ref = nn.MultiheadAttention(self._d, num_heads=num_heads, batch_first=True)

            self._norm_ref = nn.LayerNorm(self._d)
            self._norm_aux = nn.LayerNorm(self._d)

            self._fusion_gate = nn.Linear(2 * self._d, self._d)

            #Positional encoding
            self.temp_enc = nn.Parameter(torch.normal(mean = 0, std = 1 / args.clip_len, size = (args.clip_len, self._d)))
            
            if self._temp_arch == 'ed_sgp_mixer':
                self._temp_fine = EDSGPMIXERLayers(feat_dim, args.clip_len, num_layers=args.n_layers, ks = args.sgp_ks, k = args.sgp_r, concat = True)
                self._pred_fine = FCLayers(self._feat_dim, args.num_classes+1)
            else:
                raise NotImplementedError(self._temp_arch)
            
            if self._radi_displacement > 0:
                self._pred_displ = FCLayers(self._feat_dim, 1)
            
            #Augmentations and crop
            self.augmentation = T.Compose([
                T.RandomApply([T.ColorJitter(hue = 0.2)], p = 0.25),
                T.RandomApply([T.ColorJitter(saturation = (0.7, 1.2))], p = 0.25),
                T.RandomApply([T.ColorJitter(brightness = (0.7, 1.2))], p = 0.25),
                T.RandomApply([T.ColorJitter(contrast = (0.7, 1.2))], p = 0.25),
                T.RandomApply([T.GaussianBlur(5)], p = 0.25),
                T.RandomHorizontalFlip(),
            ])

            #Standarization
            self.standarization = T.Compose([
                T.Normalize(mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225)) #Imagenet mean and std
            ])

            #Augmentation at test time
            self.augmentationI = T.Compose([
                T.RandomHorizontalFlip(p = 1.0)
            ])

            #Croping in case of using it
            self.croping = args.crop_dim
            if self.croping != None:
                self.cropT = T.RandomCrop((self.croping, self.croping))
                self.cropI = T.CenterCrop((self.croping, self.croping))
            else:
                self.cropT = torch.nn.Identity()
                self.cropI = torch.nn.Identity()

        def forward(self, x, y = None, inference=False, augment_inference=False):
            
            x = self.normalize(x) #Normalize to 0-1
            
            is_multiview = x.ndim == 6
            if is_multiview:
                b_mv, v_mv, t_mv, c_mv, h_mv, w_mv = x.shape
                x = x.view(b_mv * v_mv, t_mv, c_mv, h_mv, w_mv)
            
            batch_size, true_clip_len, channels, height, width = x.shape

            if not inference:
                x = x.view(-1, channels, height, width)
                if self.croping != None:
                    height = self.croping
                    width = self.croping
                x = self.cropT(x) #same crop for all frames
                x = x.view(batch_size, true_clip_len, channels, height, width)
                x = self.augment(x) #augmentation per-batch
                x = self.standarize(x) #standarization imagenet stats

            else:
                x = x.view(-1, channels, height, width)
                if self.croping != None:
                    height = self.croping
                    width = self.croping
                x = self.cropI(x) #same center crop for all frames
                x = x.view(batch_size, true_clip_len, channels, height, width)
                if augment_inference:
                    x = self.augmentI(x)
                x = self.standarize(x)

            clip_len = true_clip_len
                        
            im_feat = self._features(
                x.view(-1, channels, height, width)
            ).reshape(batch_size, clip_len, self._d)

            im_feat = im_feat + self.temp_enc.expand(batch_size, -1, -1)

            if self._temp_arch == 'ed_sgp_mixer':
                im_feat = self._temp_fine(im_feat)
                
                if is_multiview:
                    im_feat = im_feat.view(b_mv, v_mv, clip_len, -1)
                    
                    ref = im_feat[:, 0]
                    aux = im_feat[:, 1]

                    ref_enriched = self._norm_ref(ref + self._cross_attention_ref2aux(ref, aux, aux)[0])
                    aux_enriched = self._norm_aux(aux + self._cross_attention_aux2ref(aux, ref, ref)[0])

                    gate = torch.sigmoid(self._fusion_gate(torch.cat([ref_enriched, aux_enriched], dim=-1)))

                    im_feat = gate * ref_enriched + (1 - gate) * aux_enriched

                if self._radi_displacement > 0:
                    displ_feat = self._pred_displ(im_feat).squeeze(-1)
                    im_feat = self._pred_fine(im_feat)
                    return {'im_feat': im_feat, 'displ_feat': displ_feat}, y

                im_feat = self._pred_fine(im_feat)
                return im_feat, y
            
            else:
                raise NotImplementedError(self._temp_arch)
        
        def normalize(self, x):
            return x / 255.
        
        def augment(self, x):
            for i in range(x.shape[0]):
                x[i] = self.augmentation(x[i])
            return x
        
        def augmentI(self, x):
            for i in range(x.shape[0]):
                x[i] = self.augmentationI(x[i])
            return x

        def standarize(self, x):
            for i in range(x.shape[0]):
                x[i] = self.standarization(x[i])
            return x
        
        def update_pred_head(self, num_classes = [1, 1]):
            self._pred_fine = FC2Layers(self._feat_dim, num_classes)
            self._pred_fine = self._pred_fine.cuda()
            self._double_head = True

        def print_stats(self):
            print('Model params:',
                sum(p.numel() for p in self.parameters()))
            print('  CNN features:',
                sum(p.numel() for p in self._features.parameters()))
            print('  Temporal:',
                sum(p.numel() for p in self._temp_fine.parameters()))
            print('  Head:',
                sum(p.numel() for p in self._pred_fine.parameters()))
            fusion_params = sum(p.numel() for p in self._cross_attention_ref2aux.parameters()) \
                          + sum(p.numel() for p in self._cross_attention_aux2ref.parameters()) \
                          + sum(p.numel() for p in self._norm_ref.parameters()) \
                          + sum(p.numel() for p in self._norm_aux.parameters()) \
                          + sum(p.numel() for p in self._fusion_gate.parameters())
            print('  Fusion (bidir cross-attn + gate):', fusion_params)

    def __init__(self, device='cuda', args=None):
        self.device = device
        self._model = TDEEDModel.Impl(args=args)
        self._model.print_stats()
        self._args = args

        self._model.to(device)
        self._num_classes = args.num_classes + 1

    def epoch(self, loader, optimizer=None, scaler=None, lr_scheduler=None,
            acc_grad_iter=1, fg_weight=5, valMAP=False, epoch_idx=None, save_batch_vis=False):

        if optimizer is None:
            inference = True
            self._model.eval()
        else:
            inference = False
            optimizer.zero_grad()
            self._model.train()

        if valMAP:
            map_labels = []
            map_preds = []

        ce_kwargs = {}
        if fg_weight != 1:
            ce_kwargs['weight'] = torch.FloatTensor(
                [1] + [fg_weight] * (self._num_classes - 1)).to(self.device)

        epoch_loss = 0.
        with torch.no_grad() if optimizer is None else nullcontext():
            for batch_idx, batch in enumerate(tqdm(loader)):
                
                frame = batch['frame'].to(self.device).float()
                label = batch['label']
                label = label.to(self.device)

                #update labels for double head
                if self._model._double_head:
                    batch_dataset = batch['dataset']
                    label = update_labels_2heads(label, batch_dataset, self._args.num_classes)

                if 'labelD' in batch.keys():
                    labelD = batch['labelD'].to(self.device).float()
                
                if 'frame2' in batch.keys():
                    frame2 = batch['frame2'].to(self.device).float()
                    label2 = batch['label2']
                    label2 = label2.to(self.device)

                    if 'labelD2' in batch.keys():
                        labelD2 = batch['labelD2'].to(self.device).float()
                        labelD_dist = torch.zeros((labelD.shape[0], label.shape[1])).to(self.device)

                    l = [random.betavariate(0.2, 0.2) for _ in range(frame2.shape[0])]

                    label_dist = torch.zeros((label.shape[0], label.shape[1], self._num_classes)).to(self.device)

                    for i in range(frame2.shape[0]):
                        frame[i] = l[i] * frame[i] + (1 - l[i]) * frame2[i]
                        lbl1 = label[i]
                        lbl2 = label2[i]

                        label_dist[i, range(label.shape[1]), lbl1] += l[i]
                        label_dist[i, range(label2.shape[1]), lbl2] += 1 - l[i]

                        if 'labelD2' in batch.keys():
                            labelD_dist[i] = l[i] * labelD[i] + (1 - l[i]) * labelD2[i]

                    label = label_dist
                    if 'labelD2' in batch.keys():
                        labelD = labelD_dist

                if valMAP:
                    labels_aux = process_labels(label, labelD if 'labelD' in batch.keys() else None,
                                        num_classes = self._num_classes)
                    map_labels.append(labels_aux.cpu())

                # Depends on whether mixup is used
                label = label.flatten() if len(label.shape) == 2 \
                    else label.view(-1, label.shape[-1])

                with torch.cuda.amp.autocast():
                    pred_out, y = self._model(frame, y = label, inference=inference)

                    predD = None
                    pred = pred_out
                    if isinstance(pred_out, dict):
                        pred = pred_out['im_feat']
                        if 'displ_feat' in pred_out:
                            predD = pred_out['displ_feat']

                    if batch_idx == 0 and save_batch_vis and epoch_idx == 0:
                        out_root = os.path.join(self._args.save_dir, 'batch_vis') \
                            if hasattr(self, '_args') and getattr(self._args, 'save_dir', None) \
                            else '/tmp/vis_batch'
                        mode = 'val' if inference else 'train'
                        try:
                            self.save_full_batch(batch, os.path.join(out_root, mode),
                                                 epoch=epoch_idx, max_clips=12,
                                                 denormalize=True, save_all_frames=True)
                        except Exception as e:
                            print(f'Warning: failed to save full batch: {e}')

                    if 'labelD' in batch.keys():
                        predD = pred_out['displ_feat'] if isinstance(pred_out, dict) and 'displ_feat' in pred_out else None
                        pred = pred_out['im_feat'] if isinstance(pred_out, dict) else pred_out

                    if valMAP:
                        if self._model._double_head:
                            map_preds.append(process_double_head(pred, predD, num_classes=self._num_classes).detach().cpu())
                        else:
                            map_preds.append(process_prediction(pred, predD).detach().cpu())

                    loss = 0.

                    if self._model._double_head:
                        b, t, c = pred.shape
                        if len(label.shape) == 2:
                            label = label.view(b, t, c)
                        if len(label.shape) == 1:
                            label = label.view(b, t)

                        for i in range(pred.shape[0]):
                            if batch_dataset[i] == 1:
                                if len(label.shape) == 3:
                                    aux_label = label[i][:, :self._args.num_classes+1]
                                elif len(label.shape) == 2:
                                    aux_label = label[i]
                                else:
                                    raise NotImplementedError
                                    
                                loss += F.cross_entropy(pred[i][:, :self._args.num_classes+1], aux_label,
                                                        weight = ce_kwargs['weight'][:self._args.num_classes+1]) / (pred.shape[0])
                                    
                            elif batch_dataset[i] == 2:
                                if len(label.shape) == 3:
                                    aux_label = label[i][:, self._args.num_classes+1:]
                                elif len(label.shape) == 2:
                                    aux_label = label[i] - (self._args.num_classes + 1)
                                else:
                                    raise NotImplementedError
                                    
                                loss += F.cross_entropy(pred[i][:, self._args.num_classes+1:], aux_label,
                                                        weight = ce_kwargs['weight'][:self._args.pretrain['num_classes']+1]) / (pred.shape[0])

                    else:
                        predictions = pred.reshape(-1, self._num_classes)

                        loss += F.cross_entropy(
                            predictions, label,
                            **ce_kwargs)    
                    
                    if 'labelD' in batch.keys():
                        predD = pred_out['displ_feat'] if isinstance(pred_out, dict) and 'displ_feat' in pred_out else None
                        lossD = F.mse_loss(predD.view(-1), labelD.view(-1), reduction = 'none').mean()
                        loss = loss + lossD

                if optimizer is not None:
                    step(optimizer, scaler, loss / acc_grad_iter,
                        lr_scheduler=lr_scheduler,
                        backward_only=(batch_idx + 1) % acc_grad_iter != 0)

                epoch_loss += loss.detach().item()
                #if 'labelD' in batch.keys():
                #    epoch_lossD += lossD.detach().item()
        
        if valMAP:
            return epoch_loss / len(loader), torch.cat(map_labels, 0), torch.cat(map_preds, 0)
        return epoch_loss / len(loader)     # Avg loss

    def unpack_batch(self, batch, to_cpu=True, denormalize=True):
        out = {}
        for k, v in batch.items():
            if k == 'attn_weights' and isinstance(v, torch.Tensor):
                out[k] = v.detach().cpu().numpy()
                continue
                
            if isinstance(v, torch.Tensor):
                t = v.detach()
                if to_cpu and t.device.type != 'cpu':
                    t = t.cpu()
                arr = t.numpy()

                if k.startswith('frame'):
                    if arr.ndim == 6:
                        if denormalize and np.issubdtype(arr.dtype, np.floating):
                            if arr.max() <= 1.1:
                                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
                            else:
                                arr = arr.clip(0, 255).astype(np.uint8)
                        elif np.issubdtype(arr.dtype, np.floating):
                            arr = arr.astype(np.uint8)

                        arr = arr.transpose(0, 1, 2, 4, 5, 3)

                    elif arr.ndim == 5:
                        if denormalize and np.issubdtype(arr.dtype, np.floating):
                            if arr.max() <= 1.1:
                                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
                            else:
                                arr = arr.clip(0, 255).astype(np.uint8)
                        elif np.issubdtype(arr.dtype, np.floating):
                            arr = arr.astype(np.uint8)

                        arr = arr.transpose(0, 1, 3, 4, 2)

                elif k.startswith('label'):
                    if np.issubdtype(arr.dtype, np.floating):
                        arr = arr.astype(np.float32)
                    else:
                        arr = arr.astype(np.int64)

                elif k.startswith('labelD') or k.startswith('contains'):
                    arr = arr.astype(np.float32)

                out[k] = arr
            else:
                out[k] = v

        return out

    def save_batch_images(self, batch, out_dir, max_clips=5, frame_indices=None, denormalize=True):
        vis = self.unpack_batch(batch, to_cpu=True, denormalize=denormalize)
        frames = vis.get('frame', None)
        labels = vis.get('label', None)

        if frames is None:
            raise ValueError('No "frame" key found in batch')

        os.makedirs(out_dir, exist_ok=True)

        if frames.ndim == 6:
            B, V, T, H, W, C = frames.shape
        else:
            B, V, T, H, W, C = frames.shape[0], 1, frames.shape[1], frames.shape[2], frames.shape[3], frames.shape[4]

        n_clips = min(max_clips, B)

        if frame_indices is None:
            idxs = sorted(list({0, T // 2, T - 1}))
        else:
            idxs = [int(i) for i in frame_indices if 0 <= int(i) < T]
            if len(idxs) == 0:
                idxs = [0]

        for i in range(n_clips):
            clip_dir = os.path.join(out_dir, f'clip_{i}')
            os.makedirs(clip_dir, exist_ok=True)

            for v in range(V):
                view_dir = os.path.join(clip_dir, f'view{v}')
                os.makedirs(view_dir, exist_ok=True)
                for t in idxs:
                    if V == 1:
                        img = frames[i, t]
                    else:
                        img = frames[i, v, t]

                    if img.dtype != np.uint8:
                        img = img.astype(np.uint8)
                    im = Image.fromarray(img)
                    im.save(os.path.join(view_dir, f'frame_{t}.png'))

            if labels is not None:
                lbls = labels[i]
                with open(os.path.join(clip_dir, 'labels.txt'), 'w') as f:
                    if lbls.ndim == 1:
                        for t in range(len(lbls)):
                            f.write(f'{t}\t{int(lbls[t])}\n')
                    elif lbls.ndim == 2:
                        argm = np.argmax(lbls, axis=1)
                        for t in range(len(argm)):
                            f.write(f'{t}\t{int(argm[t])}\n')
                    else:
                        f.write('labels shape: ' + str(lbls.shape) + '\n')

        return out_dir

    def save_full_batch(self, batch, out_root, epoch=None, max_clips=5, denormalize=True, save_all_frames=False):
        vis = self.unpack_batch(batch, to_cpu=True, denormalize=denormalize)

        out_dir = out_root
        if epoch is not None:
            out_dir = os.path.join(out_root, f'epoch_{epoch}')
        os.makedirs(out_dir, exist_ok=True)

        try:
            if isinstance(batch, dict):
                with open(os.path.join(out_dir, 'raw_batch_keys.txt'), 'w') as rf:
                    rf.write(repr(list(batch.keys())))
                if 'frame_paths' in batch:
                    try:
                        with open(os.path.join(out_dir, 'raw_frame_paths.txt'), 'w') as rfp:
                            rfp.write(repr(batch['frame_paths']))
                    except Exception:
                        pass
        except Exception:
            pass

        arrays = {k: v for k, v in vis.items() if isinstance(v, np.ndarray)}
        try:
            np.savez_compressed(os.path.join(out_dir, 'batch_arrays.npz'), **arrays)
        except Exception as e:
            for k, v in arrays.items():
                try:
                    np.save(os.path.join(out_dir, f'{k}.npy'), v)
                except Exception:
                    pass

        meta = {}
        for k, v in vis.items():
            if isinstance(v, np.ndarray):
                meta[k] = {'shape': list(v.shape), 'dtype': str(v.dtype)}
            else:
                meta[k] = {'type': str(type(v))}
                
        if 'attn_weights' in vis:
            attn = vis['attn_weights']
            if isinstance(attn, np.ndarray):
                try:
                    np.save(os.path.join(out_dir, 'attn_weights.npy'), attn)
                except:
                    pass
                
                try:
                    import matplotlib.pyplot as plt
                    plt.figure(figsize=(10, 8))
                    if attn.ndim == 3: 
                        data = attn[0]
                    elif attn.ndim == 4: 
                         data = attn[0].mean(axis=0)
                    else:
                        data = None
                        
                    if data is not None:
                        plt.imshow(data, cmap='viridis', interpolation='nearest', aspect='auto')
                        plt.colorbar()
                        plt.title('Attention Weights (0: Ref, 1: Aux)')
                        plt.xlabel('Auxiliary Time')
                        plt.ylabel('Reference Time')
                        plt.savefig(os.path.join(out_dir, 'attn_heatmap.png'))
                        plt.close()
                except Exception as e:
                    print(f"Failed to plot attention: {e}")

        try:
            with open(os.path.join(out_dir, 'vis_keys.txt'), 'w') as fk:
                fk.write(repr(list(vis.keys())))
        except Exception:
            pass

        with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
            json.dump(meta, f, indent=2)

        frames = vis.get('frame', None)
        labels_vis = vis.get('label', None)

        contains_vis = vis.get('contains_event', None)
        if contains_vis is None:
            contains_vis = vis.get('contains', None)

        if frames is not None:
            if frames.ndim == 6:
                B, V, T, H, W, C = frames.shape
            else:
                B, V, T, H, W, C = frames.shape[0], 1, frames.shape[1], frames.shape[2], frames.shape[3], frames.shape[4]

            n_clips = min(max_clips, B)
            for i in range(n_clips):
                clip_dir = os.path.join(out_dir, f'clip_{i}')
                os.makedirs(clip_dir, exist_ok=True)

                if save_all_frames:
                    idxs = list(range(T))
                else:
                    idxs = sorted(list({0, T // 2, T - 1}))

                for v in range(V):
                    view_dir = os.path.join(clip_dir, f'view{v}')
                    os.makedirs(view_dir, exist_ok=True)
                    for t in idxs:
                        if V == 1:
                            img = frames[i, t]
                        else:
                            img = frames[i, v, t]
                        if img.dtype != np.uint8:
                            img = img.astype(np.uint8)
                        Image.fromarray(img).save(os.path.join(view_dir, f'frame_{t}.png'))

                if 'frame_paths' in vis:
                    try:
                        fp_all = vis['frame_paths']

                        if isinstance(fp_all, (list, tuple, np.ndarray)):
                            fp_item = fp_all[i]
                        else:
                            fp_item = fp_all
                        with open(os.path.join(clip_dir, 'frame_paths.txt'), 'w') as ffp:
                            ffp.write(repr(fp_item))
                    except Exception:
                        pass

                if labels_vis is not None:
                    lbls = labels_vis[i]

                    with open(os.path.join(clip_dir, 'labels.txt'), 'w') as f:
                        if lbls.ndim == 1:
                            for t in range(len(lbls)):
                                f.write(f'{t}\t{int(lbls[t])}\n')
                            pos = np.where(lbls != 0)[0]
                        elif lbls.ndim == 2:
                            argm = np.argmax(lbls, axis=1)
                            for t in range(len(argm)):
                                f.write(f'{t}\t{int(argm[t])}\n')
                            pos = np.where(argm != 0)[0]
                        else:
                            f.write('labels shape: ' + str(lbls.shape) + '\n')
                            pos = np.array([])

                    with open(os.path.join(clip_dir, 'label_frames.txt'), 'w') as fpos:
                        for p in pos:
                            fpos.write(f'{int(p)}\n')

                if 'label2' in vis:
                    try:
                        lbl2_all = vis['label2']
                        if i < lbl2_all.shape[0]:
                            lbl2 = lbl2_all[i]
                            with open(os.path.join(clip_dir, 'labels_frame2.txt'), 'w') as f2:
                                if lbl2.ndim == 1:
                                    for t in range(len(lbl2)):
                                        f2.write(f'{t}\t{int(lbl2[t])}\n')
                                    pos2 = np.where(lbl2 != 0)[0]
                                elif lbl2.ndim == 2:
                                    argm2 = np.argmax(lbl2, axis=1)
                                    for t in range(len(argm2)):
                                        f2.write(f'{t}\t{int(argm2[t])}\n')
                                    pos2 = np.where(argm2 != 0)[0]
                                else:
                                    f2.write('label2 shape: ' + str(lbl2.shape) + '\n')
                                    pos2 = np.array([])

                            try:
                                np.save(os.path.join(clip_dir, 'label2.npy'), lbl2)
                            except Exception:
                                pass
                    except Exception:
                        pass

                if contains_vis is not None:
                    try:
                        val = float(contains_vis[i])
                        with open(os.path.join(clip_dir, 'contains_event.txt'), 'w') as fc:
                            fc.write(str(val) + '\n')
                    except Exception:
                        pass

                if 'labelD' in vis:
                    try:
                        np.save(os.path.join(clip_dir, 'labelD.npy'), vis['labelD'][i])
                    except Exception:
                        pass

                if 'frame2' in vis:
                    f2 = vis['frame2']

                    if i < f2.shape[0]:
                        if f2.ndim == 6:
                            for v in range(f2.shape[1]):
                                f2_dir = os.path.join(clip_dir, 'frame2', f'view{v}')
                                os.makedirs(f2_dir, exist_ok=True)
                                for t in idxs:
                                    img2 = f2[i, v, t]
                                    if img2.dtype != np.uint8:
                                        img2 = img2.astype(np.uint8)
                                    Image.fromarray(img2).save(os.path.join(f2_dir, f'frame2_{t}.png'))
                        else:
                            f2_dir = os.path.join(clip_dir, 'frame2')
                            os.makedirs(f2_dir, exist_ok=True)
                            for t in idxs:
                                img2 = f2[i, t]
                                if img2.dtype != np.uint8:
                                    img2 = img2.astype(np.uint8)
                                Image.fromarray(img2).save(os.path.join(f2_dir, f'frame2_{t}.png'))

        return out_dir

    def predict(self, seq, use_amp=True, augment_inference = False):
        
        if not isinstance(seq, torch.Tensor):
            seq = torch.FloatTensor(seq)
        if len(seq.shape) == 4: # (L, C, H, W)
            seq = seq.unsqueeze(0)
        if seq.device != self.device:
            seq = seq.to(self.device)
        seq = seq.float()

        self._model.eval()
        with torch.no_grad():
            with torch.cuda.amp.autocast() if use_amp else nullcontext():
                pred, y = self._model(seq, inference=True, augment_inference = augment_inference)
            if isinstance(pred, dict):
                predD = pred['displ_feat']
                pred = pred['im_feat']
                if isinstance(pred, list):
                    pred = pred[0]
                if isinstance(predD, list):
                    predD = predD[0]
                if self._model._double_head:
                    pred = process_double_head(pred, predD, num_classes = self._args.num_classes+1)
                else:
                    pred = process_prediction(pred, predD)
                pred_cls = torch.argmax(pred, axis=2)
                return pred_cls.cpu().numpy(), pred.cpu().numpy()
            if isinstance(pred, tuple):
                pred = pred[0]
            if len(pred.shape) > 3:
                pred = pred[-1]
            else:
                pred = torch.softmax(pred, axis=2)

            pred_cls = torch.argmax(pred, axis=2)
            return pred_cls.cpu().numpy(), pred.cpu().numpy()
        
def update_labels_2heads(labels, datasets, num_classes1 = 1):
    for i in range(len(datasets)):
        if datasets[i] == 2:
            labels[i] = labels[i] + num_classes1 + 1

    return labels
