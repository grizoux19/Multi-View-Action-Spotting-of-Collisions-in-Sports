#!/usr/bin/env python3

"""
File containing classes related to the frame datasets.
"""

#Standard imports
from util.io import load_json, load_text
import os
import random
import numpy as np
import copy
import torch
from torch.utils.data import Dataset
import torchvision
from tqdm import tqdm
import pickle
import math

#Local imports


#Constants

# Pad the start/end of videos with empty frames
DEFAULT_PAD_LEN = 5
FPS_SN = 25


class ActionSpotDataset(Dataset):

    def __init__(
            self,
            classes,                    # dict of class names to idx
            label_file,                 # path to label json
            frame_dir,                  # path to frames
            store_dir,                  # path to store files (with frames path and labels per clip)
            store_mode,                 # 'store' or 'load'
            modality,                   # [rgb, bw, flow]
            clip_len,                   # Number of frames per clip
            dataset_len,                # Number of clips
            stride=1,                   # Downsample frame rate
            overlap=1,                  # Overlap between clips (in proportion to clip_len)
            radi_displacement=0,        # Radius of displacement for labels
            mixup=False,                # Mixup usage
            pad_len=DEFAULT_PAD_LEN,    # Number of frames to pad the start
                                        # and end of videos
            dataset = 'finediving'     # Dataset name
    ):
        self._src_file = label_file
        self._labels = load_json(label_file)
        self._split = label_file.split('/')[-1].split('.')[0]
        self._class_dict = classes
        self._video_idxs = {x['video']: i for i, x in enumerate(self._labels)}
        self._dataset = dataset
        self._store_dir = store_dir
        self._store_mode = store_mode
        assert store_mode in ['store', 'load']
        self._clip_len = clip_len
        assert clip_len > 0
        self._stride = stride
        assert stride > 0
        if overlap != 1:
            self._overlap = int((1-overlap) * clip_len)
        else:
            self._overlap = 1
        assert overlap >= 0 and overlap <= 1
        self._dataset_len = dataset_len
        assert dataset_len > 0
        self._pad_len = pad_len
        assert pad_len >= 0

        # Label modifications
        self._radi_displacement = radi_displacement

        #Mixup
        self._mixup = mixup        

        #Frame reader class
        self._frame_reader = FrameReader(frame_dir, modality, dataset = dataset)

        #Variables for SN & SNB label paths if datastes
        if (self._dataset == 'soccernet') | (self._dataset == 'soccernetball'):
            global LABELS_SN_PATH
            global LABELS_SNB_PATH
            LABELS_SN_PATH = load_text(os.path.join('data', 'soccernet', 'labels_path.txt'))[0]
            LABELS_SNB_PATH = load_text(os.path.join('data', 'soccernetball', 'labels_path.txt'))[0]

        #Store or load clips
        if self._store_mode == 'store':
            self._store_clips()
        elif self._store_mode == 'load':
            self._load_clips()

        self._total_len = len(self._frame_paths)

    def _store_clips(self):
        #Initialize frame paths list
        self._frame_paths = []
        self._labels_store = []
        if self._radi_displacement > 0:
            self._labelsD_store = []
        for video in tqdm(self._labels):
            video_len = int(video['num_frames'])

            #Different label file for SoccerNet (and we require the half for frames):
            if self._dataset == 'soccernet':
                video_half = int(video['video'][-1])
                labels_file = load_json(os.path.join(LABELS_SN_PATH, "/".join(video['video'].split('/')[:-1]) + '/Labels-v2.json'))['annotations']
            elif self._dataset == 'soccernetball':
                video_half = 1
                labels_file = load_json(os.path.join(LABELS_SNB_PATH, video['video'] + '/Labels-ball.json'))['annotations']
            else:
                labels_file = video['events']

            for base_idx in range(-self._pad_len * self._stride, max(0, video_len - 1 + (2 * self._pad_len - self._clip_len) * self._stride), self._overlap):

                if self._dataset == 'finegym':
                    frames_paths = self._frame_reader.load_paths(video['video'], base_idx, base_idx + self._clip_len * self._stride, stride=self._stride, 
                                        source_info = video['_source_info'])
                else:
                    frames_paths = self._frame_reader.load_paths(video['video'], base_idx, base_idx + self._clip_len * self._stride, stride=self._stride)

                labels = []
                if self._radi_displacement >= 0:
                    labelsD = []
                for event in labels_file:
                    
                    #For SoccerNet dataset different label file
                    if (self._dataset == 'soccernet') | (self._dataset == 'soccernetball'):
                        event_half = int(event['gameTime'][0])
                        if event_half == video_half:
                            event_frame = int(int(event['position']) / 1000 * FPS_SN) #miliseconds to frames
                            label_idx = (event_frame - base_idx) // self._stride

                            if self._radi_displacement >= 0:
                                if (label_idx >= -self._radi_displacement and label_idx < self._clip_len + self._radi_displacement):
                                    label = self._class_dict[event['label']]
                                    for i in range(max(0, label_idx - self._radi_displacement), min(self._clip_len, label_idx + self._radi_displacement + 1)):
                                        labels.append({'label': label, 'label_idx': i})
                                        labelsD.append({'displ': i - label_idx, 'label_idx': i})

                            else: #EXCLUDE OR MODIFY FOR RADI OF 0
                                if (label_idx >= -self._dilate_len and label_idx < self._clip_len + self._dilate_len):
                                    label = self._class_dict[event['label']]
                                    for i in range(max(0, label_idx - self._dilate_len), min(self._clip_len, label_idx + self._dilate_len + 1)):
                                        labels.append({'label': label, 'label_idx': i})
                    
                    #For other datasets
                    else:
                        event_frame = event['frame']
                        label_idx = (event_frame - base_idx) // self._stride

                        if self._radi_displacement >= 0:
                            if (label_idx >= -self._radi_displacement and label_idx < self._clip_len + self._radi_displacement):
                                label = self._class_dict[event['label']]
                                for i in range(max(0, label_idx - self._radi_displacement), min(self._clip_len, label_idx + self._radi_displacement + 1)):
                                    labels.append({'label': label, 'label_idx': i})
                                    labelsD.append({'displ': i - label_idx, 'label_idx': i})
                        else: #EXCLUDE OR MODIFY FOR RADI OF 0
                            if (label_idx >= -self._dilate_len and label_idx < self._clip_len + self._dilate_len):
                                label = self._class_dict[event['label']]
                                for i in range(max(0, label_idx - self._dilate_len), min(self._clip_len, label_idx + self._dilate_len + 1)):
                                    labels.append({'label': label, 'label_idx': i})

                if frames_paths[1] != -1: #in case no frames were available

                    #For SoccerNet only include clips with events
                    if self._dataset == 'soccernet':
                        if len(labels) > 0:
                            self._frame_paths.append(frames_paths)
                            self._labels_store.append(labels)
                            if self._radi_displacement > 0:
                                self._labelsD_store.append(labelsD)
                    else:
                        self._frame_paths.append(frames_paths)
                        self._labels_store.append(labels)
                        if self._radi_displacement > 0:
                            self._labelsD_store.append(labelsD)

        #Save to store
        store_path = os.path.join(self._store_dir, 'LEN' + str(self._clip_len) + 'DIS' + str(self._radi_displacement) + 'SPLIT' + self._split)

        if not os.path.exists(store_path):
            os.makedirs(store_path)

        with open(store_path + '/frame_paths.pkl', 'wb') as f:
            pickle.dump(self._frame_paths, f)
        with open(store_path + '/labels.pkl', 'wb') as f:
            pickle.dump(self._labels_store, f)
        if self._radi_displacement > 0:
            with open(store_path + '/labelsD.pkl', 'wb') as f:
                pickle.dump(self._labelsD_store, f)
        print('Stored clips to ' + store_path)
        return
    
    def _load_clips(self):
        store_path = os.path.join(self._store_dir, 'LEN' + str(self._clip_len) + 'DIS' + str(self._radi_displacement) + 'SPLIT' + self._split)
        
        with open(store_path + '/frame_paths.pkl', 'rb') as f:
            self._frame_paths = pickle.load(f)
        with open(store_path + '/labels.pkl', 'rb') as f:
            self._labels_store = pickle.load(f)
        if self._radi_displacement > 0:
            with open(store_path + '/labelsD.pkl', 'rb') as f:
                self._labelsD_store = pickle.load(f)
        print('Loaded clips from ' + store_path)
        return

    def _get_one(self):
        #Get random index
        idx = random.randint(0, self._total_len - 1)

        #Get frame_path and labels dict
        frames_path = self._frame_paths[idx]
        dict_label = self._labels_store[idx]
        if self._radi_displacement > 0:
            dict_labelD = self._labelsD_store[idx]

        

        #Load frames
        frames = self._frame_reader.load_frames(frames_path, pad=True, stride=self._stride)

        #Process labels
        labels = np.zeros(self._clip_len, np.int64)
        for label in dict_label:
            labels[label['label_idx']] = label['label']

        if self._radi_displacement > 0:
            labelsD = np.zeros(self._clip_len, np.int64)
            for label in dict_labelD:
                labelsD[label['label_idx']] = label['displ']

            return {'frame': frames, 'contains_event': int(np.sum(labels) > 0),
                    'label': labels, 'labelD': labelsD}

        return {'frame': frames, 'contains_event': int(np.sum(labels) > 0),
                'label': labels}

    def __getitem__(self, unused):
        ret = self._get_one()
        
        if self._mixup:
            mix = self._get_one()    # Sample another clip
            
            ret['frame2'] = mix['frame']
            ret['contains_event2'] = mix['contains_event']
            ret['label2'] = mix['label']
            if self._radi_displacement > 0:
                ret['labelD2'] = mix['labelD']

        return ret

    def __len__(self):
        return self._dataset_len

    def print_info(self):
        _print_info_helper(self._src_file, self._labels)



class FrameReader:

    def __init__(self, frame_dir, modality, dataset):
        self._frame_dir = frame_dir
        self.modality = modality
        self.dataset = dataset

    def read_frame(self, frame_path):
        img = torchvision.io.read_image(frame_path) #.float() / 255 -> into model normalization / augmentations
        return img
    
    def load_paths(self, video_name, start, end, stride=1, source_info = None):

        if self.dataset == 'finediving':
            video_name = video_name.replace('__', '/')
            path = os.path.join(self._frame_dir, video_name)
            frame0 = sorted(os.listdir(path))[0]
            ndigits = len(frame0[:-4])
            frame0 = int(frame0[:-4])

        if self.dataset == 'tennis':
            frame0 = int(video_name.split('_')[-2])
            video_name = '_'.join(video_name.split('_')[:-2])
            path = os.path.join(self._frame_dir, video_name)

        if self.dataset == 'finegym':
            frame0 = source_info['start_frame'] - source_info['pad'][0]
            video_name = video_name.split('_')[0]  
            path = os.path.join(self._frame_dir, video_name)

        if self.dataset == 'soccernetball':
            path = os.path.join(self._frame_dir, video_name)

        found_start = -1
        pad_start = 0
        pad_end = 0
        for frame_num in range(start, end, stride):

            if frame_num < 0:
                pad_start += 1
                continue

            if pad_end > 0:
                pad_end += 1
                continue
            
            if self.dataset == 'finediving':
                frame = frame0 + frame_num
                frame_path = os.path.join(path, str(frame).zfill(ndigits) + '.jpg')
                base_path = path

            elif (self.dataset == 'fs_comp') | (self.dataset == 'fs_perf'):
                frame = frame_num
                frame_path = os.path.join(self._frame_dir, video_name, 'frame' + str(frame) + '.jpg')
                base_path = os.path.join(self._frame_dir, video_name)
                ndigits = -1

            elif self.dataset == 'soccernet':
                frame = frame_num
                frame_path = os.path.join(self._frame_dir, video_name, 'frame' + str(frame) + '.jpg')
                base_path = os.path.join(self._frame_dir, video_name)   
                ndigits = -1      

            elif self.dataset == 'tennis':
                frame = frame0 + frame_num
                frame_path = os.path.join(path, 'frame' + str(frame) + '.jpg')
                base_path = path
                ndigits = -1

            elif self.dataset == 'finegym':
                frame = frame0 + frame_num
                frame_path = os.path.join(path, 'frame' + str(frame) + '.jpg')
                base_path = path
                ndigits = -1

            elif self.dataset == 'soccernetball':
                frame = frame_num
                frame_path = os.path.join(path, 'frame' + str(frame) + '.jpg')
                base_path = path
                ndigits = -1
            
            exist_frame = os.path.exists(frame_path)
            if exist_frame & (found_start == -1):
                found_start = frame

            if not exist_frame:
                pad_end += 1

        ret = [base_path, found_start, pad_start, pad_end, ndigits, (end-start) // stride]

        return ret
    
    def load_frames(self, paths, pad=False, stride=1):
        base_path = paths[0]
        start = paths[1]
        pad_start = paths[2]
        pad_end = paths[3]
        ndigits = paths[4]
        length = paths[5]

        ret = []
        if ndigits == -1:
            #if self.dataset == 'soccernet':
            #    path = base_path + '/'
            #else:
            path = os.path.join(base_path, 'frame')
            _ = [ret.append(self.read_frame(path + str(start + j * stride) + '.jpg')) for j in range(length - pad_start - pad_end)]

        else:
            path = base_path + '/'
            _ = [ret.append(self.read_frame(path + str(start + j * stride).zfill(ndigits) + '.jpg')) for j in range(length - pad_start - pad_end)]

        ret = torch.stack(ret, dim=int(len(ret[0].shape) == 4))

        # Always pad start, but only pad end if requested
        if pad_start > 0 or (pad and pad_end > 0):
            ret = torch.nn.functional.pad(
                ret, (0, 0, 0, 0, 0, 0, pad_start, pad_end if pad else 0))            

        return ret
    

class ActionSpotVideoDataset(Dataset):

    def __init__(
            self,
            classes,
            label_file,
            frame_dir,
            modality,
            clip_len,
            overlap_len=0,
            stride=1,
            pad_len=DEFAULT_PAD_LEN,
            dataset = 'finediving'
    ):
        self._src_file = label_file
        self._labels = load_json(label_file)
        self._class_dict = classes
        self._video_idxs = {x['video']: i for i, x in enumerate(self._labels)}
        self._clip_len = clip_len
        self._stride = stride
        self._dataset = dataset

        self._frame_reader = FrameReaderVideo(frame_dir, modality, dataset = dataset)

        self._clips = []
        for l in self._labels:
            has_clip = False
            for i in range(
                -pad_len * self._stride,
                max(0, l['num_frames'] - (overlap_len * stride)), \
                # Need to ensure that all clips have at least one frame
                (clip_len - overlap_len) * self._stride
            ):
                has_clip = True
                if self._dataset == 'finegym':
                    self._clips.append((l['video'], i, l['_source_info']))
                else:
                    self._clips.append((l['video'], i))
            assert has_clip, l

        #Variables for SN & SNB label paths if datastes
        if (self._dataset == 'soccernet') | (self._dataset == 'soccernetball'):
            global LABELS_SN_PATH
            global LABELS_SNB_PATH
            LABELS_SN_PATH = load_text(os.path.join('data', 'soccernet', 'labels_path.txt'))[0]
            LABELS_SNB_PATH = load_text(os.path.join('data', 'soccernetball', 'labels_path.txt'))[0]

    def __len__(self):
        return len(self._clips)

    def __getitem__(self, idx):
        if self._dataset == 'finegym':
            video_name, start, source_info = self._clips[idx]
        else:
            video_name, start = self._clips[idx]

        if self._dataset == 'finegym':
            frames = self._frame_reader.load_frames(
                video_name, start,
                start + self._clip_len * self._stride, pad=True,
                stride=self._stride, source_info = source_info)
        else:
            frames = self._frame_reader.load_frames(
                video_name, start, start + self._clip_len * self._stride, pad=True,
                stride=self._stride)

        return {'video': video_name, 'start': start // self._stride,
                'frame': frames}

    def get_labels(self, video):
        meta = self._labels[self._video_idxs[video]]
        if self._dataset == 'soccernet':
            labels_file = load_json(os.path.join(LABELS_SN_PATH, "/".join(meta['video'].split('/')[:-1]) + '/Labels-v2.json'))['annotations']
            labels_half = int(video[-1])
        elif self._dataset == 'soccernetball':
            labels_file = load_json(os.path.join(LABELS_SNB_PATH, meta['video'] + '/Labels-ball.json'))['annotations']
            labels_half = 1
        else:
            labels_file = meta['events']
            labels_half = 0
        
        num_frames = meta['num_frames']
        num_labels = math.ceil(num_frames / self._stride) 
        #num_labels = num_frames // self._stride

        #if (num_frames % self._stride != 0) & ((self._dataset != 'soccernet') & (self._dataset != 'soccernetball')):
        #    num_labels += 1
        labels = np.zeros(num_labels, np.int64)
        for event in labels_file:
            if (self._dataset == 'soccernet') | (self._dataset == 'soccernetball'):
                frame = int(int(event['position']) / 1000 * FPS_SN)
                half = int(event['gameTime'][0])
            else:
                frame = event['frame']
                half = 0
            if (half == labels_half):
                if (frame < num_frames):
                    labels[frame // self._stride] = self._class_dict[event['label']]
                else:
                    print('Warning: {} >= {} is past the end {}'.format(
                        frame, num_frames, meta['video']))
        return labels

    @property
    def videos(self):
        if (self._dataset == 'soccernet') | (self._dataset == 'soccernetball'):
            return sorted([
                (v['video'], math.ceil(v['num_frames'] / self._stride),
                FPS_SN / self._stride) for v in self._labels])
        return sorted([
            (v['video'], math.ceil(v['num_frames'] / self._stride),
            v['fps'] / self._stride) for v in self._labels])

    @property
    def labels(self):
        assert self._stride > 0
        if self._stride == 1:
            return self._labels
        else:
            labels = []
            for x in self._labels:
                x_copy = copy.deepcopy(x)
                
                if (self._dataset == 'soccernet') | (self._dataset == 'soccernetball'):
                    x_copy['fps'] = FPS_SN / self._stride
                else:
                    x_copy['fps'] /= self._stride
                x_copy['num_frames'] //= self._stride

                if self._dataset == 'soccernet':
                    labels_file = load_json(os.path.join(LABELS_SN_PATH, "/".join(x_copy['video'].split('/')[:-1]) + '/Labels-v2.json'))['annotations']
                    for e in labels_file:
                        half = int(e['gameTime'][0])
                        if half == int(x_copy['video'][-1]):
                            e['frame'] = int(int(e['position']) / 1000 * FPS_SN) // self._stride
                    x_copy['events'] = labels_file

                elif self._dataset == 'soccernetball':
                    labels_file = load_json(os.path.join(LABELS_SNB_PATH, x_copy['video'] + '/Labels-ball.json'))['annotations']
                    for e in labels_file:
                        e['frame'] = int(int(e['position']) / 1000 * FPS_SN) // self._stride
                    x_copy['events'] = labels_file

                else:
                    for e in x_copy['events']:
                        e['frame'] //= self._stride

                labels.append(x_copy)
            return labels

    def print_info(self):
        num_frames = sum([x['num_frames'] for x in self._labels])
        #num_events = sum([len(x['events']) for x in self._labels])
        #print('{} : {} videos, {} frames ({} stride), {:0.5f}% non-bg'.format(
        #    self._src_file, len(self._labels), num_frames, self._stride,
        #    num_events / num_frames * 100))
        print('{} : {} videos, {} frames ({} stride)'.format(
            self._src_file, len(self._labels), num_frames, self._stride)
        )
        

class FrameReaderVideo:

    def __init__(self, frame_dir, modality, dataset):
        self._frame_dir = frame_dir
        self._modality = modality
        assert self._modality == 'rgb'
        self._dataset = dataset

    def read_frame(self, frame_path):
        img = torchvision.io.read_image(frame_path) #/ 255 -> modified for ActionSpotVideoDataset (to be compatible with train reading without / 255)
        return img

    def load_frames(self, video_name, start, end, pad=False, stride=1, source_info = None):
        ret = []
        n_pad_start = 0
        n_pad_end = 0

        if self._dataset == 'finediving':
            video_name = video_name.replace('__', '/')
            path = os.path.join(self._frame_dir, video_name)
            frame0 = sorted(os.listdir(path))[0]
            ndigits = len(frame0[:-4])
            frame0 = int(frame0[:-4])
        
        if self._dataset == 'tennis':
            frame0 = int(video_name.split('_')[-2])
            video_name = '_'.join(video_name.split('_')[:-2])
            path = os.path.join(self._frame_dir, video_name)

        if self._dataset == 'finegym':
            frame0 = source_info['start_frame'] - source_info['pad'][0]
            video_name = video_name.split('_')[0]  
            path = os.path.join(self._frame_dir, video_name)

        for frame_num in range(start, end, stride):

            if frame_num < 0:
                n_pad_start += 1
                continue
            
            if self._dataset == 'finediving':
                frame_path = os.path.join(path, str(frame0 + frame_num).zfill(ndigits) + '.jpg')

            elif (self._dataset == 'fs_comp') or (self._dataset == 'fs_perf'):
                frame_path = os.path.join(
                    self._frame_dir, video_name, 'frame' + str(frame_num) + '.jpg'
                )

            elif self._dataset == 'soccernet':
                frame_path = os.path.join(
                    self._frame_dir, video_name, 'frame' + str(frame_num) + '.jpg'
                    #self._frame_dir, video_name, str(frame_num) + '.jpg'
                )

            elif self._dataset == 'soccernetball':
                frame_path = os.path.join(self._frame_dir, video_name, 'frame' + str(frame_num) + '.jpg')
            
            elif self._dataset == 'tennis':
                frame_path = os.path.join(path, 'frame' + str(frame0 + frame_num) + '.jpg')

            elif self._dataset == 'finegym':
                frame_path = os.path.join(path, 'frame' + str(frame0 + frame_num) + '.jpg')     
                
            try:
                img = self.read_frame(frame_path)
                ret.append(img)
            except RuntimeError:
                # print('Missing file!', frame_path)
                n_pad_end += 1

        if len(ret) == 0:
            return -1 # Return -1 if no frames were loaded

        # In the multicrop case, the shape is (B, T, C, H, W)
        ret = torch.stack(ret, dim=int(len(ret[0].shape) == 4))

        # Always pad start, but only pad end if requested
        if n_pad_start > 0 or (pad and n_pad_end > 0):
            ret = torch.nn.functional.pad(
                ret, (0, 0, 0, 0, 0, 0, n_pad_start, n_pad_end if pad else 0))
        return ret
    


def _print_info_helper(src_file, labels):
        num_frames = sum([x['num_frames'] for x in labels])
        print('{} : {} videos, {} frames'.format(
            src_file, len(labels), num_frames))


class PoseReader:
    
    def __init__(self, pose_dir, num_joints=17, in_channels=3,
                 depth_dir=None, video_width=1920, video_height=1080):
        self._pose_dir = pose_dir
        self._num_joints = num_joints
        self._in_channels = in_channels
        self._pose_cache = {}  
        self._depth_cache = {}  
        self._pos3d_cache = {} 
        self._pose_index = None 
        self._depth_dir = depth_dir
        self._video_width = video_width
        self._video_height = video_height

    _UNICODE_SPACES = (
        ' '  
        ' '  
        ' '  
        ' '  
        ' ' 
        ' '  
        ' '  
        '　'  
        ' '  
        '﻿' 
    )

    @staticmethod
    def _norm(s):
        for ch in PoseReader._UNICODE_SPACES:
            s = s.replace(ch, ' ')
        return s

    @staticmethod
    def _strip_set_letter(s):
        import re
        while re.search(r' [A-F]$', s):
            s = re.sub(r' [A-F]$', '', s)
        return s

    def _build_pose_index(self):
        index = {}
        for fname in os.listdir(self._pose_dir):
            if fname.endswith('_vitpose.pt'):
                stem = fname[:-len('_vitpose.pt')]
                index[self._norm(stem)] = os.path.join(self._pose_dir, fname)
        self._pose_index = index

    def _load_video_poses(self, video_name):
        if video_name not in self._pose_cache:
            if self._pose_index is None:
                self._build_pose_index()

            direct_stem = self._norm(video_name)

            video_id = video_name.split('/')[-1]
            stem2 = self._norm('1 ' + self._strip_set_letter(video_id))

            pose_path = self._pose_index.get(direct_stem) \
                     or self._pose_index.get(stem2)

            if pose_path is None:
                partial_name = direct_stem[:15]
                candidates = [k for k in self._pose_index if partial_name in k][:5]
                if not candidates:
                    candidates = list(self._pose_index.keys())[:5]
                raise FileNotFoundError(
                    f'Pose file not found for "{video_name}".\n'
                    f'  direct_stem bytes: {direct_stem.encode()}\n'
                    f'  stem2 bytes:       {stem2.encode()}\n'
                    f'  Index candidates:  {candidates}\n'
                    f'  In: {self._pose_dir}'
                )
            self._pose_cache[video_name] = torch.load(
                pose_path, map_location='cpu', weights_only=False)
        return self._pose_cache[video_name]

    def _load_depth_cache(self, video_name):
        if video_name not in self._depth_cache:
            if self._depth_dir is None:
                self._depth_cache[video_name] = None
            elif self._depth_dir.endswith('.pt'):
                print(f'Loading precomputed depths from {self._depth_dir}')
                self._depth_cache[video_name] = torch.load(
                    self._depth_dir, map_location='cpu', weights_only=False)
            else:
                pt_path = os.path.join(
                    self._depth_dir,
                    video_name.replace('/', '_') + '_mean_depths.pt'
                )
                if os.path.exists(pt_path):
                    print(f'Loading precomputed depths from {pt_path}')
                    self._depth_cache[video_name] = torch.load(
                        pt_path, map_location='cpu', weights_only=False)
                else:
                    self._depth_cache[video_name] = self._depth_dir
        return self._depth_cache[video_name]

    def _load_pos3d_cache(self, video_name):
        if video_name not in self._pos3d_cache:
            if self._depth_dir is None or self._depth_dir.endswith('.pt'):
                self._pos3d_cache[video_name] = None
            else:
                pt_path = os.path.join(
                    self._depth_dir,
                    video_name.replace('/', '_') + '_pos3d.pt'
                )
                if os.path.exists(pt_path):
                    self._pos3d_cache[video_name] = torch.load(
                        pt_path, map_location='cpu', weights_only=False)
                else:
                    self._pos3d_cache[video_name] = None
        return self._pos3d_cache[video_name]

    def _get_mean_depth_from_npz(self, frame_idx, keypoints):
        depth_h, depth_w = 280, 504
        npz_path = os.path.join(self._depth_dir, f'frame_{frame_idx}.npz')
        if not os.path.exists(npz_path):
            return torch.zeros(keypoints.shape[0])

        depth_map = np.load(npz_path, allow_pickle=True)['depth']
        n_players = keypoints.shape[0]
        result = torch.zeros(n_players)
        for p in range(n_players):
            xs = (keypoints[p, :, 0] * depth_w / self._video_width).long().clamp(0, depth_w - 1)
            ys = (keypoints[p, :, 1] * depth_h / self._video_height).long().clamp(0, depth_h - 1)
            result[p] = torch.tensor(depth_map[ys, xs], dtype=torch.float32).mean()
        return result

    def load_clip_poses(self, video_name, start, clip_len, stride, max_players):
        pose_dict = self._load_video_poses(video_name)
        depth_data = self._load_depth_cache(video_name)
        pos3d_data = self._load_pos3d_cache(video_name)

        poses = torch.zeros(clip_len, max_players, self._num_joints, self._in_channels)
        mean_depths = torch.zeros(clip_len, max_players)
        pos3d = torch.zeros(clip_len, max_players, 3)

        for t_idx in range(clip_len):
            frame_idx = start + t_idx * stride
            if frame_idx not in pose_dict:
                continue

            player_data = pose_dict[frame_idx]
            n_players = min(player_data.shape[0], max_players)
            kps_flat = player_data[:n_players, 5:5 + self._num_joints * self._in_channels]
            kps = kps_flat.reshape(n_players, self._num_joints, self._in_channels)
            poses[t_idx, :n_players] = kps

            if depth_data is None or n_players == 0:
                continue

            if isinstance(depth_data, dict):
                if frame_idx in depth_data:
                    d = depth_data[frame_idx][:n_players]
                    mean_depths[t_idx, :n_players] = d
            else:
                mean_depths[t_idx, :n_players] = self._get_mean_depth_from_npz(
                    frame_idx, kps)

            if pos3d_data is not None and frame_idx in pos3d_data:
                p = pos3d_data[frame_idx][:n_players]
                pos3d[t_idx, :n_players] = p

        return poses, mean_depths, pos3d


class PoseSpotDataset(Dataset):

    def __init__(
            self,
            classes,
            label_file,
            pose_dir,
            store_dir,
            store_mode,
            clip_len,
            dataset_len,
            stride=1,
            overlap=1,
            radi_displacement=0,
            mixup=False,
            pad_len=DEFAULT_PAD_LEN,
            dataset='ontario',
            max_players=20,
            num_joints=17,
            pose_in_channels=3,
            depth_dir=None,
            video_width=1920,
            video_height=1080,
            bg_ratio=0.0,
    ):
        self._src_file = label_file
        self._labels = load_json(label_file)
        self._split = label_file.split('/')[-1].split('.')[0]
        self._class_dict = classes
        self._dataset = dataset
        self._store_dir = store_dir
        self._store_mode = store_mode
        self._clip_len = clip_len
        self._stride = stride
        self._dataset_len = dataset_len
        self._pad_len = pad_len
        self._radi_displacement = radi_displacement
        self._mixup = mixup
        self._max_players = max_players
        self._bg_ratio = bg_ratio
        self._use_depth = depth_dir is not None

        if overlap != 1:
            self._overlap = int((1 - overlap) * clip_len)
        else:
            self._overlap = 1

        self._pose_reader = PoseReader(pose_dir, num_joints, pose_in_channels,
                                       depth_dir=depth_dir,
                                       video_width=video_width,
                                       video_height=video_height)

        self._multiview = any('views' in v for v in self._labels)

        if self._store_mode == 'store':
            self._store_clips()
        elif self._store_mode == 'load':
            self._load_clips()

        self._total_len = len(self._clip_info)

    def _store_clips(self):
        self._clip_info = []
        self._labels_store = []
        self._bg_clip_info = []
        self._bg_labels_store = []
        if self._radi_displacement > 0:
            self._labelsD_store = []
            self._bg_labelsD_store = []

        for video in tqdm(self._labels):
            video_len = int(video['num_frames'])
            video_name = video['video']
            labels_file = video['events']
            ref_fps = video.get('fps', 30.0)

            aux_views = []
            if self._multiview:
                views = video.get('views', [])
                aux_views = sorted([v for v in views if not v['is_ref']],
                                   key=lambda v: v.get('offset', 0))

            for base_idx in range(
                -self._pad_len * self._stride,
                max(0, video_len - 1 + (2 * self._pad_len - self._clip_len) * self._stride),
                self._overlap
            ):
                aux_info = None
                if aux_views:
                    start_time = base_idx / ref_fps
                    if len(aux_views) == 1:
                        best_aux = aux_views[0]
                    else:
                        best_aux = None
                        for v in aux_views:
                            if v.get('offset', 0) <= start_time:
                                best_aux = v
                            else:
                                break
                    if best_aux is not None:
                        aux_offset = best_aux.get('offset', 0)
                        aux_fps = best_aux.get('_fps', ref_fps)
                        aux_start = int((start_time - aux_offset) * aux_fps)
                        if aux_start >= 0:
                            aux_info = {'video': best_aux['video'], 'start': aux_start}

                labels = []
                labelsD = []
                for event in labels_file:
                    event_frame = event['frame']
                    label_idx = (event_frame - base_idx) // self._stride
                    if self._radi_displacement >= 0:
                        if label_idx >= -self._radi_displacement and label_idx < self._clip_len + self._radi_displacement:
                            label = self._class_dict[event['label']]
                            for i in range(max(0, label_idx - self._radi_displacement),
                                           min(self._clip_len, label_idx + self._radi_displacement + 1)):
                                labels.append({'label': label, 'label_idx': i})
                                labelsD.append({'displ': i - label_idx, 'label_idx': i})

                clip_entry = {'video': video_name, 'base_idx': base_idx, 'aux': aux_info}
                if len(labels) > 0:
                    self._clip_info.append(clip_entry)
                    self._labels_store.append(labels)
                    if self._radi_displacement > 0:
                        self._labelsD_store.append(labelsD)
                else:
                    self._bg_clip_info.append(clip_entry)
                    self._bg_labels_store.append([])
                    if self._radi_displacement > 0:
                        self._bg_labelsD_store.append([])

        n_event = len(self._clip_info)
        if self._bg_ratio > 0 and self._bg_clip_info:
            n_bg = round(n_event * self._bg_ratio / (1 - self._bg_ratio))
            n_bg = min(n_bg, len(self._bg_clip_info))
            indices = random.sample(range(len(self._bg_clip_info)), n_bg)
            self._clip_info     += [self._bg_clip_info[i] for i in indices]
            self._labels_store  += [self._bg_labels_store[i] for i in indices]
            if self._radi_displacement > 0:
                self._labelsD_store += [self._bg_labelsD_store[i] for i in indices]
        else:
            n_bg = 0
        print(f'  Event clips: {n_event}, Background clips added: {n_bg}')

        mv_suffix = '_MV' if self._multiview else ''
        store_path = os.path.join(
            self._store_dir,
            'POSE_LEN' + str(self._clip_len) + 'DIS' + str(self._radi_displacement) + 'SPLIT' + self._split + mv_suffix
        )
        if not os.path.exists(store_path):
            os.makedirs(store_path)

        with open(store_path + '/clip_info.pkl', 'wb') as f:
            pickle.dump(self._clip_info, f)
        with open(store_path + '/labels.pkl', 'wb') as f:
            pickle.dump(self._labels_store, f)
        if self._radi_displacement > 0:
            with open(store_path + '/labelsD.pkl', 'wb') as f:
                pickle.dump(self._labelsD_store, f)
        print('Stored pose clips to ' + store_path)
        print(f'  Event clips: {len(self._clip_info)}, Background clips: {len(self._bg_clip_info)}')

    def _load_clips(self):
        mv_suffix = '_MV' if self._multiview else ''
        store_path = os.path.join(
            self._store_dir,
            'POSE_LEN' + str(self._clip_len) + 'DIS' + str(self._radi_displacement) + 'SPLIT' + self._split + mv_suffix
        )
        with open(store_path + '/clip_info.pkl', 'rb') as f:
            self._clip_info = pickle.load(f)
        with open(store_path + '/labels.pkl', 'rb') as f:
            self._labels_store = pickle.load(f)
        if self._radi_displacement > 0:
            with open(store_path + '/labelsD.pkl', 'rb') as f:
                self._labelsD_store = pickle.load(f)
        print('Loaded pose clips from ' + store_path)

    def _get_one(self):
        idx = random.randint(0, self._total_len - 1)
        clip = self._clip_info[idx]
        dict_label = self._labels_store[idx]

        poses_ref, mean_depths, pos3d = self._pose_reader.load_clip_poses(
            clip['video'], clip['base_idx'], self._clip_len,
            self._stride, self._max_players
        )
        if self._multiview:
            aux = clip.get('aux')
            poses_aux = None
            if aux is not None:
                try:
                    poses_aux, _, _ = self._pose_reader.load_clip_poses(
                        aux['video'], aux['start'], self._clip_len,
                        self._stride, self._max_players
                    )
                except FileNotFoundError as e:
                    if not hasattr(self, '_missing_aux_warned'):
                        self._missing_aux_warned = set()
                    if aux['video'] not in self._missing_aux_warned:
                        print(f'[WARNING] Aux pose file not found, falling back to ref: {e}')
                        self._missing_aux_warned.add(aux['video'])
            if poses_aux is None:
                poses_aux = poses_ref.clone()
            poses = torch.stack([poses_ref, poses_aux], dim=0)
        else:
            poses = poses_ref

        labels = np.zeros(self._clip_len, np.int64)
        for label in dict_label:
            labels[label['label_idx']] = label['label']

        ret = {'frame': poses, 'contains_event': int(np.sum(labels) > 0), 'label': labels}

        if self._use_depth:
            ret['pos3d'] = pos3d 

        if self._radi_displacement > 0:
            dict_labelD = self._labelsD_store[idx]
            labelsD = np.zeros(self._clip_len, np.int64)
            for label in dict_labelD:
                labelsD[label['label_idx']] = label['displ']
            ret['labelD'] = labelsD

        return ret

    def __getitem__(self, unused):
        ret = self._get_one()
        if self._mixup:
            mix = self._get_one()
            ret['frame2'] = mix['frame']
            ret['contains_event2'] = mix['contains_event']
            ret['label2'] = mix['label']
            if self._radi_displacement > 0:
                ret['labelD2'] = mix['labelD']
        return ret

    def __len__(self):
        return self._dataset_len

    def print_info(self):
        _print_info_helper(self._src_file, self._labels)


class PoseSpotVideoDataset(Dataset):

    def __init__(
            self,
            classes,
            label_file,
            pose_dir,
            clip_len,
            overlap_len=0,
            stride=1,
            pad_len=DEFAULT_PAD_LEN,
            dataset='ontario',
            max_players=20,
            num_joints=17,
            pose_in_channels=3,
            depth_dir=None,
            video_width=1920,
            video_height=1080
    ):
        self._src_file = label_file
        self._labels = load_json(label_file)
        self._class_dict = classes
        self._video_idxs = {x['video']: i for i, x in enumerate(self._labels)}
        self._clip_len = clip_len
        self._stride = stride
        self._dataset = dataset
        self._max_players = max_players
        self._use_depth = depth_dir is not None

        self._pose_reader = PoseReader(pose_dir, num_joints, pose_in_channels,
                                       depth_dir=depth_dir,
                                       video_width=video_width,
                                       video_height=video_height)

        self._multiview = any('views' in v for v in self._labels)

        self._clips = []
        for l in self._labels:
            has_clip = False
            for i in range(
                -pad_len * self._stride,
                max(0, l['num_frames'] - (overlap_len * stride)),
                (clip_len - overlap_len) * self._stride
            ):
                has_clip = True
                self._clips.append((l['video'], i))
            assert has_clip, l

    def __len__(self):
        return len(self._clips)

    def __getitem__(self, idx):
        video_name, start = self._clips[idx]
        poses_ref, mean_depths, pos3d = self._pose_reader.load_clip_poses(
            video_name, start, self._clip_len, self._stride, self._max_players
        )
        if self._multiview:
            meta = self._labels[self._video_idxs[video_name]]
            views = meta.get('views', [])
            aux_views = sorted([v for v in views if not v['is_ref']],
                               key=lambda v: v.get('offset', 0))
            poses_aux = None
            if aux_views:
                ref_fps = meta.get('fps', 30.0)
                start_time = start / ref_fps
                if len(aux_views) == 1:
                    best_aux = aux_views[0]
                else:
                    best_aux = None
                    for v in aux_views:
                        if v.get('offset', 0) <= start_time:
                            best_aux = v
                        else:
                            break
                if best_aux is not None:
                    aux_offset = best_aux.get('offset', 0)
                    aux_fps = best_aux.get('_fps', ref_fps)
                    aux_start = int((start_time - aux_offset) * aux_fps)
                    if aux_start >= 0:
                        try:
                            poses_aux, _, _ = self._pose_reader.load_clip_poses(
                                best_aux['video'], aux_start, self._clip_len,
                                self._stride, self._max_players
                            )
                        except FileNotFoundError as e:
                            if not hasattr(self, '_missing_aux_warned'):
                                self._missing_aux_warned = set()
                            if best_aux['video'] not in self._missing_aux_warned:
                                print(f'[WARNING] Aux pose file not found, falling back to ref: {e}')
                                self._missing_aux_warned.add(best_aux['video'])
            if poses_aux is None:
                poses_aux = poses_ref.clone()
            poses = torch.stack([poses_ref, poses_aux], dim=0)  # (2, T, M, J, C)
        else:
            poses = poses_ref
        ret = {'video': video_name, 'start': start // self._stride, 'frame': poses}
        if self._use_depth:
            ret['pos3d'] = pos3d
        return ret

    def get_labels(self, video):
        meta = self._labels[self._video_idxs[video]]
        labels_file = meta['events']
        num_frames = meta['num_frames']
        num_labels = math.ceil(num_frames / self._stride)

        labels = np.zeros(num_labels, np.int64)
        for event in labels_file:
            frame = event['frame']
            if frame < num_frames:
                labels[frame // self._stride] = self._class_dict[event['label']]
        return labels

    @property
    def videos(self):
        return sorted([
            (v['video'], math.ceil(v['num_frames'] / self._stride),
             v['fps'] / self._stride) for v in self._labels])

    @property
    def labels(self):
        if self._stride == 1:
            return self._labels
        labels = []
        for x in self._labels:
            x_copy = copy.deepcopy(x)
            x_copy['fps'] /= self._stride
            x_copy['num_frames'] //= self._stride
            for e in x_copy['events']:
                e['frame'] //= self._stride
            labels.append(x_copy)
        return labels

    def print_info(self):
        num_frames = sum([x['num_frames'] for x in self._labels])
        print('{} : {} videos, {} frames ({} stride)'.format(
            self._src_file, len(self._labels), num_frames, self._stride))


class ActionSpotDatasetJoint(Dataset):

    def __init__(
            self,
            dataset1,
            dataset2
    ):
        self._dataset1 = dataset1
        self._dataset2 = dataset2
        

    def __getitem__(self, unused):

        if random.random() < 0.5:
            data = self._dataset1.__getitem__(unused)
            data['dataset'] = 1
            return data
        else:
            data = self._dataset2.__getitem__(unused)
            data['dataset'] = 2
            return data

    def __len__(self):
        return self._dataset1.__len__() + self._dataset2.__len__()