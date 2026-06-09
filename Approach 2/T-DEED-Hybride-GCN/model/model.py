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


#Local imports
from model.modules import BaseRGBModel, EDSGPMIXERLayers, FCLayers, FC2Layers, step, process_prediction, process_double_head, process_labels
from model.shift import make_temporal_shift
from model.stgcn import STGCN, InterPlayerGCN

class TDEEDModel(BaseRGBModel):

    class Impl(nn.Module):

        def __init__(self, args = None):
            super().__init__()
            self._modality = args.modality
            assert self._modality in ['rgb', 'pose'], 'Only rgb and pose supported'
            self._temp_arch = args.temporal_arch
            assert self._temp_arch in ['ed_sgp_mixer'], 'Only ed_sgp_mixer supported for now'
            self._radi_displacement = args.radi_displacement
            self._feature_arch = args.feature_arch
            self._double_head = False

            if self._modality == 'pose':
                num_joints = getattr(args, 'num_joints', 17) # Nombre de joint skeleton
                pose_in_channels = getattr(args, 'pose_in_channels', 2) # Nombre de canaux d'entrée pour les coordonnées de pose (2 pour x,y + 1 pour score de confiance, par exemple)
                gcn_layers = getattr(args, 'gcn_layers', 4) # Nombre de couche du modèle
                gcn_base_channels = getattr(args, 'gcn_base_channels', 64) # Nombre de canaux de base pour construire les couches GCN
                gcn_out_channels = getattr(args, 'gcn_out_channels', 256) # Dimension de sortie par joueur
                self._max_players = getattr(args, 'max_players', 20) # Nombre maximum de joueurs
                self._pool_mode = getattr(args, 'pool_mode', 'max') # Pooling
                self._multiview_pose = getattr(args, 'multiview', False)
                if self._multiview_pose:
                    self._fusion_fc = nn.Linear(gcn_out_channels * 2, gcn_out_channels)

                if self._feature_arch == 'stgcn':
                    self._features = STGCN(
                        in_channels=pose_in_channels,
                        num_joints=num_joints,
                        out_channels=gcn_out_channels,
                    )
                
                self._use_depth = getattr(args, 'depth_dir', None) is not None # Si on utilise la profondeur moyenne par joueur
                self._gcn_dim = gcn_out_channels  # Dimension de sortie du GCN par joueur
                self._d = gcn_out_channels        # Toujours gcn_dim après projection
                self._require_clip_len = -1 # Pas besoin de longueuer fixe

                # Projection (gcn_dim+1) → gcn_dim appliquée juste après l'ajout de la profondeur
                if self._use_depth:
                    self._depth_proj = nn.Linear(self._gcn_dim + 1, self._gcn_dim)

                # Graph entre joueurs (travaille toujours en gcn_dim)
                inter_threshold = getattr(args, 'inter_player_threshold', None) # Distance en mètre entre joueur
                self._inter_player_threshold = inter_threshold
                if inter_threshold is not None:
                    self._inter_player_gcn = InterPlayerGCN(self._d)

            else:
                assert 'rny' in self._feature_arch, 'Only rny supported for RGB'

                if self._feature_arch.startswith(('rny002', 'rny008')):
                    features = timm.create_model({
                        'rny002': 'regnety_002',
                        'rny008': 'regnety_008',
                    }[self._feature_arch.rsplit('_', 1)[0]], pretrained=True)
                    feat_dim = features.head.fc.in_features
                    features.head.fc = nn.Identity()
                    self._d = feat_dim
                else:
                    raise NotImplementedError(args._feature_arch)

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

            #Positional encoding
            self.temp_enc = nn.Parameter(torch.normal(mean = 0, std = 1 / args.clip_len, size = (args.clip_len, self._d)))

            if self._temp_arch == 'ed_sgp_mixer':
                self._temp_fine = EDSGPMIXERLayers(feat_dim, args.clip_len, num_layers=args.n_layers, ks=args.sgp_ks, k=args.sgp_r, concat=True)
                self._pred_fine = FCLayers(self._feat_dim, args.num_classes+1)
            else:
                raise NotImplementedError(self._temp_arch)

            if self._radi_displacement > 0:
                self._pred_displ = FCLayers(self._feat_dim, 1)

            #Augmentations and crop (RGB only)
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

        def forward(self, x, y=None, inference=False, augment_inference=False, pos3d=None):

            if self._modality == 'pose':
                return self.forward_pose(x, y, inference, pos3d=pos3d)
            else:
                return self.forward_rgb(x, y, inference, augment_inference)

        def forward_pose(self, x, y=None, inference=False, pos3d=None):
            """Forward pass for pose modality.

            Args:
                x:     (B, T, M, J, C) or (B, 2, T, M, J, C) for multiview
                pos3d: (B, T, M, 3) optional — 3D positions in meters [X, Y, Z]
            """
            is_multiview = x.ndim == 6
            if is_multiview:
                B, n_views, T, M, V, C = x.shape
                x = x.reshape(B * n_views, T, M, V, C)
            else:
                B, T, M, V, C = x.shape
                n_views = 1

            B_eff = B * n_views

            pos3d_eff = (pos3d.repeat_interleave(n_views, dim=0)
                         if (is_multiview and pos3d is not None) else pos3d)
            mask = (x.abs().sum(dim=(-1, -2)) > 0)  # (B_eff, T, M)

            x_flat = x.reshape(B_eff * T * M, V, C).permute(0, 2, 1)  # (B_eff*T*M, C, V)
            player_feat = self._features(x_flat)                             # (B_eff*T*M, D)
            player_feat = player_feat.reshape(B_eff, T, M, self._gcn_dim)   # (B_eff, T, M, D)

            # Met l'embedding des joueurs à 0 si le joueur est nul
            player_feat = player_feat * mask.unsqueeze(-1).float()

            if pos3d_eff is not None and self._use_depth:
                depth_z = (pos3d_eff[:, :, :, 2] * mask.float()).unsqueeze(-1)  # (B_eff, T, M, 1)
                node_feat = torch.cat([player_feat, depth_z], dim=-1)            # (B_eff, T, M, gcn_dim+1)
                node_feat = self._depth_proj(node_feat)                          # (B_eff, T, M, gcn_dim)
            else:
                node_feat = player_feat  # (B_eff, T, M, gcn_dim)

            # Graph entre joueurs (distances 3D en mètres depuis pos3d)
            if self._inter_player_threshold is not None:
                with torch.no_grad():
                    mf = mask.float()
                    if pos3d_eff is not None:
                        diff = pos3d_eff.unsqueeze(3) - pos3d_eff.unsqueeze(2)  # (B_eff, T, M, M, 3)
                        dist = diff.norm(dim=-1)                                  # (B_eff, T, M, M)
                        A = (dist < self._inter_player_threshold).float()
                    else:
                        A = torch.ones(B_eff, T, M, M, device=x.device)
                    A = A * mf.unsqueeze(3) * mf.unsqueeze(2)

                node_flat = node_feat.reshape(B_eff * T, M, -1)
                A_flat    = A.reshape(B_eff * T, M, M)
                node_flat = self._inter_player_gcn(node_flat, A_flat)
                node_feat = node_flat.reshape(B_eff, T, M, -1)

            if self._pool_mode == 'max':
                node_pool = node_feat.clone()
                node_pool[~mask.unsqueeze(-1).expand_as(node_feat)] = float('-inf')
                im_feat = node_pool.max(dim=2)[0]          # (B, T, feat_dim)
                im_feat[~mask.any(dim=2)] = 0.0
            else: 
                num_valid = mask.sum(dim=2, keepdim=True).clamp(min=1).float()
                im_feat = node_feat.sum(dim=2) / num_valid  # (B, T, feat_dim)

            # Print les info une seule fois
            if not inference and not hasattr(self, '_printed_feat'):
                self._printed_feat = True
                enc = self._feature_arch.upper()
                gcn_tag = f' → InterPlayerGCN (thr={self._inter_player_threshold})' \
                          if self._inter_player_threshold is not None else ''
                print(f'\n[{enc}{gcn_tag}] Encoded vector shape: {im_feat.shape}')
                print(f'[{enc}] Node features (before pool): {node_feat.shape}')
                if pos3d_eff is not None:
                    p = pos3d_eff[0, 0, 0]
                    print(f'[{enc}] pos3d player 0 frame 0: X={p[0].item():.3f}m  Y={p[1].item():.3f}m  Z={p[2].item():.3f}m')
                print(f'[{enc}] Valid players/frame (batch 0): {mask[0].sum(dim=-1).tolist()[:10]}...\n')

            # Positional encoding + temporal module
            im_feat = im_feat + self.temp_enc.expand(B_eff, -1, -1)

            if self._temp_arch == 'ed_sgp_mixer':
                im_feat = self._temp_fine(im_feat)  # (B_eff, T, D)

                if is_multiview:
                    im_feat = im_feat.reshape(B, n_views, T, -1)
                    im_feat = self._fusion_fc(
                        torch.cat([im_feat[:, 0], im_feat[:, 1]], dim=-1)
                    )  # (B, T, D)

            if self._radi_displacement > 0:
                displ_feat = self._pred_displ(im_feat).squeeze(-1)
                im_feat = self._pred_fine(im_feat)
                return {'im_feat': im_feat, 'displ_feat': displ_feat}, y

            im_feat = self._pred_fine(im_feat)
            return im_feat, y

        def forward_rgb(self, x, y=None, inference=False, augment_inference=False):
            """Forward pass for RGB modality (original T-DEED)."""
            x = self.normalize(x) #Normalize to 0-1
            batch_size, true_clip_len, channels, height, width = x.shape

            if not inference:
                x.view(-1, channels, height, width)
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
            encoder_name = self._feature_arch.upper() if self._modality == 'pose' else 'CNN'
            print(f'  {encoder_name} features:',
                sum(p.numel() for p in self._features.parameters()))
            if hasattr(self, '_temp_fine'):
                print('  Temporal:',
                    sum(p.numel() for p in self._temp_fine.parameters()))
            print('  Head:',
                sum(p.numel() for p in self._pred_fine.parameters()))

    def __init__(self, device='cuda', args=None):
        self.device = device
        self._model = TDEEDModel.Impl(args=args)
        self._model.print_stats()
        self._args = args

        self._model.to(device)
        self._num_classes = args.num_classes + 1

    def epoch(self, loader, optimizer=None, scaler=None, lr_scheduler=None,
            acc_grad_iter=1, fg_weight=5, valMAP=False):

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

                pos3d = None
                if 'pos3d' in batch:
                    pos3d = batch['pos3d'].to(self.device).float()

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
                    pred, y = self._model(frame, y=label, inference=inference,
                                          pos3d=pos3d)

                    if 'labelD' in batch.keys():
                        predD = pred['displ_feat']
                        pred = pred['im_feat']

                    if valMAP:
                        pred_aux = process_prediction(pred, predD)
                        map_preds.append(pred_aux.cpu())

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
                        lossD = F.mse_loss(predD, labelD, reduction = 'none')
                        lossD = (lossD).mean()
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

    def predict(self, seq, use_amp=True, augment_inference=False, pos3d=None):

        if not isinstance(seq, torch.Tensor):
            seq = torch.FloatTensor(seq)
        if len(seq.shape) == 4:  # (L, C, H, W) or (T, M, V, C)
            seq = seq.unsqueeze(0)
        if seq.device != self.device:
            seq = seq.to(self.device)
        seq = seq.float()

        if pos3d is not None:
            if not isinstance(pos3d, torch.Tensor):
                pos3d = torch.FloatTensor(pos3d)
            if len(pos3d.shape) == 3:  # (T, M, 3)
                pos3d = pos3d.unsqueeze(0)
            pos3d = pos3d.to(self.device).float()

        self._model.eval()
        with torch.no_grad():
            with torch.cuda.amp.autocast() if use_amp else nullcontext():
                pred, y = self._model(seq, inference=True, augment_inference=augment_inference,
                                      pos3d=pos3d)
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
