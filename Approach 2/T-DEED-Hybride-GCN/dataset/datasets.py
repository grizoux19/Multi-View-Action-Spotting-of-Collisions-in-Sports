"""
File containing the function to load all the frame datasets.
"""

#Standard imports
import os

#Local imports
from util.dataset import load_classes
from dataset.frame import (ActionSpotDataset, ActionSpotVideoDataset,
                           ActionSpotDatasetJoint, PoseSpotDataset, PoseSpotVideoDataset)

#Constants
STRIDE = 1
STRIDE_SN = 12
STRIDE_SNB = 2
OVERLAP = 0.9
OVERLAP_SN = 0.5

def get_datasets(args):
    classes = load_classes(os.path.join('data', args.dataset, 'class.txt'))

    dataset_len = args.epoch_num_frames // args.clip_len
    stride = STRIDE
    overlap = OVERLAP
    if args.dataset == 'soccernet':
        stride = STRIDE_SN
        overlap = OVERLAP_SN
    elif args.dataset == 'soccernetball':
        stride = STRIDE_SNB

    print('Dataset size:', dataset_len)

    if args.modality == 'pose':
        return _get_pose_datasets(args, classes, dataset_len, stride, overlap)
    else:
        return _get_rgb_datasets(args, classes, dataset_len, stride, overlap)


def _get_pose_datasets(args, classes, dataset_len, stride, overlap):
    pose_dir = args.pose_dir
    max_players = getattr(args, 'max_players', 20)
    num_joints = getattr(args, 'num_joints', 17)
    pose_in_channels = getattr(args, 'pose_in_channels', 3)

    depth_dir = getattr(args, 'depth_dir', None)
    video_width = getattr(args, 'video_width', 1920)
    video_height = getattr(args, 'video_height', 1080)

    pose_kwargs = {
        'stride': stride, 'overlap': overlap,
        'radi_displacement': args.radi_displacement,
        'mixup': args.mixup, 'dataset': args.dataset,
        'max_players': max_players, 'num_joints': num_joints,
        'pose_in_channels': pose_in_channels,
        'depth_dir': depth_dir,
        'video_width': video_width, 'video_height': video_height,
        'bg_ratio': getattr(args, 'bg_ratio', 0.0),
    }

    train_data = PoseSpotDataset(
        classes, os.path.join('data', args.dataset, 'train.json'),
        pose_dir, args.store_dir, args.store_mode,
        args.clip_len, dataset_len, **pose_kwargs)
    train_data.print_info()

    pose_kwargs['mixup'] = False

    val_data = PoseSpotDataset(
        classes, os.path.join('data', args.dataset, 'val.json'),
        pose_dir, args.store_dir, args.store_mode,
        args.clip_len, dataset_len // 4, **pose_kwargs)
    val_data.print_info()

    val_data_frames = None
    if args.criterion == 'map':
        val_data_frames = PoseSpotVideoDataset(
            classes, os.path.join('data', args.dataset, 'val.json'),
            pose_dir, args.clip_len,
            overlap_len=0, stride=stride, dataset=args.dataset,
            max_players=max_players, num_joints=num_joints,
            pose_in_channels=pose_in_channels,
            depth_dir=depth_dir, video_width=video_width, video_height=video_height)

    return classes, None, train_data, val_data, val_data_frames


def _get_rgb_datasets(args, classes, dataset_len, stride, overlap):
    """Build RGB-based datasets (original T-DEED)."""
    dataset_kwargs = {
        'stride': stride, 'overlap': overlap, 'radi_displacement': args.radi_displacement,
        'mixup': args.mixup, 'dataset': args.dataset
    }

    train_data = ActionSpotDataset(
        classes, os.path.join('data', args.dataset, 'train.json'),
        args.frame_dir, args.store_dir, args.store_mode,
        args.modality, args.clip_len, dataset_len, **dataset_kwargs)
    train_data.print_info()

    dataset_kwargs['mixup'] = False

    val_data = ActionSpotDataset(
        classes, os.path.join('data', args.dataset, 'val.json'),
        args.frame_dir, args.store_dir, args.store_mode,
        args.modality, args.clip_len, dataset_len // 4, **dataset_kwargs)
    val_data.print_info()

    val_data_frames = None
    if args.criterion == 'map':
        val_data_frames = ActionSpotVideoDataset(
            classes, os.path.join('data', args.dataset, 'val.json'),
            args.frame_dir, args.modality, args.clip_len,
            overlap_len=0, stride=stride, dataset=args.dataset)

    pretrain_classes = None
    if args.pretrain != None:
        stride_pretrain = STRIDE
        overlap_pretrain = OVERLAP
        if args.pretrain['dataset'] == 'soccernet':
            stride_pretrain = STRIDE_SNB
            overlap_pretrain = OVERLAP_SN
        elif args.dataset == 'soccernetball':
            stride_pretrain = STRIDE_SNB

        dataset_pretrain_kwargs = {
            'stride': stride_pretrain, 'overlap': overlap_pretrain,
            'radi_displacement': args.radi_displacement,
            'mixup': args.mixup, 'dataset': args.pretrain['dataset']
        }

        pretrain_classes = load_classes(os.path.join('data', args.pretrain['dataset'], 'class.txt'))

        pretrain_train_data = ActionSpotDataset(
            pretrain_classes, os.path.join('data', args.pretrain['dataset'], 'train.json'),
            args.pretrain['frame_dir'], args.pretrain['store_dir'], args.store_mode,
            args.modality, args.clip_len, dataset_len, **dataset_pretrain_kwargs)
        pretrain_train_data.print_info()

        dataset_pretrain_kwargs['mixup'] = False

        pretrain_val_data = ActionSpotDataset(
            pretrain_classes, os.path.join('data', args.pretrain['dataset'], 'val.json'),
            args.pretrain['frame_dir'], args.pretrain['store_dir'], args.store_mode,
            args.modality, args.clip_len, dataset_len // 4, **dataset_pretrain_kwargs)
        pretrain_val_data.print_info()

        train_data = ActionSpotDatasetJoint(train_data, pretrain_train_data)
        val_data = ActionSpotDatasetJoint(val_data, pretrain_val_data)

    return classes, pretrain_classes, train_data, val_data, val_data_frames
