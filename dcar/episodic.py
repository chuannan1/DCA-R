"""TaskAdapter frame sampling and augmentation, with portable annotations."""
from PIL import Image, ImageEnhance
import torch
import numpy as np
import torchvision.transforms as transforms
import os
from dcar.data import read_rows
transformtypedict = dict(Brightness=ImageEnhance.Brightness, Contrast=ImageEnhance.Contrast, Sharpness=ImageEnhance.Sharpness, Color=ImageEnhance.Color)


def identity_label(value):
    # 顶层函数可被 Windows spawn 序列化，数值行为与原 lambda x:x 相同。
    return value


class SubVideoDataset:
    def __init__(self, sub_meta, cl, transform=transforms.ToTensor(), target_transform=identity_label, random_select=False, num_segments=None, return_metadata=False, image_tmpl='img_{:05d}.jpg'):
        self.sub_meta = sub_meta
        # self.video_list = [x.strip().split(' ') for x in open(sub_meta)]
        self.image_tmpl = image_tmpl
        self.cl = cl 
        self.transform = transform
        self.target_transform = target_transform
        self.random_select = random_select
        self.num_segments = num_segments
        # 默认关闭；导出时附带真实视频/帧索引，不增加随机抽样。
        self.return_metadata = return_metadata
    
    def __getitem__(self,i):
        # image_path = os.path.join( self.sub_meta[i])
        assert len(self.sub_meta[i]) == 2
        full_path = self.sub_meta[i][0]
        num_frames = self.sub_meta[i][1]
        num_segments = self.num_segments
        if self.random_select and num_frames>8 : # random sample
            # frame_id = np.random.randint(num_frames)
            average_duration = num_frames // num_segments
            frame_id = np.multiply(list(range(num_segments)), average_duration)
            frame_id = frame_id + np.random.randint(average_duration, size=num_segments)
        else:
            # frame_id = num_frames//2
            tick = num_frames / float(num_segments)
            frame_id = np.array([int(tick / 2.0 + tick * x) for x in range(num_segments)])
        frame_id = frame_id + 1 # idx >= 1

        img_group = []
        for k in range(self.num_segments):
            img_path = os.path.join(full_path,self.image_tmpl.format(frame_id[k]))
            with Image.open(img_path) as image:
                img = self.transform(image.convert('RGB'))
            img_group.append(img)
        img_group = torch.stack(img_group,0)
        target = self.target_transform(self.cl)
        # print('ok',image_path)
        if self.return_metadata:
            return img_group, target, {
                "video": full_path,
                "frame_ids": torch.as_tensor(frame_id.copy(), dtype=torch.long),
                "num_frames": int(num_frames),
            }
        return img_group, target

    def __len__(self):
        return len(self.sub_meta)


class TransformLoader:
    def __init__(self, image_size, 
                    #normalize_param    = dict(mean= [0.485, 0.456, 0.406] , std=[0.229, 0.224, 0.225]),#imagenet归一化参数
                    #normalize_param    = dict(mean= [0.376, 0.401, 0.431] , std=[0.224, 0.229, 0.235]),#本来的参数
                 normalize_param    =dict(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),#CLIP归一化参数
                 jitter_param       = dict(Brightness=0.4, Contrast=0.4, Color=0.4)):
        self.image_size = image_size
        self.normalize_param = normalize_param
        self.jitter_param = jitter_param
    
    def parse_transform(self, transform_type):
        if transform_type=='ImageJitter':
            method = ImageJitter( self.jitter_param )
            return method
        method = getattr(transforms, transform_type)
        if transform_type=='RandomResizedCrop':
            return method(self.image_size) 
        elif transform_type=='CenterCrop':
            return method(self.image_size) 
        elif transform_type=='Resize':
            return method([int(self.image_size*1.15), int(self.image_size*1.15)])
        elif transform_type=='Normalize':
            return method(**self.normalize_param )
        elif transform_type=='RandomCrop':
            return method([self.image_size, self.image_size])
        else:
            return method()

    def get_composed_transform(self, aug = False):
        if aug:
            #transform_list = ['RandomResizedCrop', 'ImageJitter', 'RandomHorizontalFlip', 'ToTensor', 'Normalize']
            # transform_list = ['Resize', 'RandomHorizontalFlip', 'RandomCrop', 'ToTensor', 'Normalize']#
            transform_list = ['Resize', 'RandomCrop', 'ToTensor', 'Normalize']#
        else:
            transform_list = ['Resize','CenterCrop', 'ToTensor','Normalize']#'Normalize'

        transform_funcs = [ self.parse_transform(x) for x in transform_list]
        transform = transforms.Compose(transform_funcs)
        return transform


class SetDataset: # frames
    def __init__(self, data_file, batch_size, transform, random_select=False, num_segments=None, return_metadata=False, data_root=None, image_tmpl='img_{:05d}.jpg'):
        # with open(data_file, 'r') as f:
            # self.meta = json.load(f)
        self.video_list = read_rows(data_file, data_root)

        self.cl_list = np.zeros(len(self.video_list),dtype=int)
        for i in range(len(self.video_list)):
            self.cl_list[i] = self.video_list[i][2]
        self.cl_list = np.unique(self.cl_list).tolist()

        self.sub_meta = {}
        for cl in self.cl_list:
            self.sub_meta[cl] = []

        for x in range(len(self.video_list)):
            root_path = self.video_list[x][0]
            num_frames = int(self.video_list[x][1])
            label = int(self.video_list[x][2])
            self.sub_meta[label].append([root_path,num_frames])

        self.sub_dataloader = [] 
        sub_data_loader_params = dict(batch_size = batch_size,
                                  shuffle = True,
                                  num_workers = 0, #use main thread only or may receive multiple batches
                                  pin_memory = False)        
        for cl in self.cl_list:
            sub_dataset = SubVideoDataset(self.sub_meta[cl], cl, transform = transform ,random_select = random_select, num_segments=num_segments, return_metadata=return_metadata, image_tmpl=image_tmpl)
            self.sub_dataloader.append( torch.utils.data.DataLoader(sub_dataset, **sub_data_loader_params) )

    def __getitem__(self,i):
        return next(iter(self.sub_dataloader[i]))

    def __len__(self):
        return len(self.cl_list)


class EpisodicBatchSampler(object):
    def __init__(self, n_classes, n_way, n_episodes):
        self.n_classes = n_classes
        self.n_way = n_way
        self.n_episodes = n_episodes

    def __len__(self):
        return self.n_episodes

    def __iter__(self):
        for i in range(self.n_episodes):
            yield torch.randperm(self.n_classes)[:self.n_way]#torch.tensor([74, 74, 48,48,48])


class ImageJitter(object):
    def __init__(self, transformdict):
        self.transforms = [(transformtypedict[k], transformdict[k]) for k in transformdict]


    def __call__(self, img):
        out = img
        randtensor = torch.rand(len(self.transforms))

        for i, (transformer, alpha) in enumerate(self.transforms):
            r = alpha*(randtensor[i]*2.0 -1.0) + 1
            out = transformer(out).enhance(r).convert('RGB')

        return out
