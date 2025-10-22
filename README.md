# SwinLip: An Efficient Visual Speech Encoder for Lip Reading Using Swin Transformer

## Dataset Preparation

1. Download [LRW Dataset](http://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrw1.html) and [CAS-VSR-W1k Dataset](https://vipl.ict.ac.cn/resources/databases/201810/t20181017_32714.html) and link `lrw_mp4` and `LRW1000_Public` in the root of this repository:

```
ln -s PATH_TO_DATA/lrw_mp4 .
ln -s PATH_TO_DATA/LRW1000_Public .
```

2. Run `scripts/prepare_lrw.py` and `scripts/prepare_lrw1000.py` to generate training samples of LRW and LRW-1000 Dataset respectively:

```
python scripts/prepare_lrw.py
python scripts/prepare_lrw1000.py 
```

The mouth videos, labels, and word boundary information will be saved in the `.pkl` format. We pack image sequence as `jpeg` format into our `.pkl` files and decoding via [PyTurboJPEG](https://github.com/lilohuang/PyTurboJPEG). If you want to use your own dataset, you may need to modify the `utils/dataset.py` file.

## Pretrain Weights

learn-an-effective-lip-reading-model-without-pains provide pretrained weight on LRW/CAS-VSR-W1k dataset for evaluation. For smaller datasets, the pretrained weights can be provide a good start point for feature extraction, finetuning, and so on.

Link of pretrained weights: [Baidu Yun](https://pan.baidu.com/s/1FuOKEX_ZI7QgobQmZdmq8A) (code: ivgl)

If you can not access to provided links, please email dalu.feng@vipl.ict.ac.cn or fengdalu@gmail.com.

## How to test

To test our provided weights, you should download the weights and place them in the root of this repository. 

For example, to test the baseline on the LRW-1000 Dataset: 

```
python main_visual.py
      --gpus='0'
      --lr=0.0003
      --batch_size=16
      --num_workers=4
      --max_epoch=50
      --test=True
      --save_prefix='checkpoints/lrw1000-swinlip/'
      --n_class=1000
      --dataset='lrw1000'
      --border=True
      --mixup=False
      --label_smooth=False
      --se=False
      --visual_backbone='swinlip'
      --num_classes=50
```

## How to train

For example, to train lrw-1000 baseline:

```
python main_visual.py
      --gpus='0'
      --lr=0.0003
      --batch_size=16
      --num_workers=4
      --max_epoch=50
      --test=False
      --save_prefix='checkpoints/lrw1000-swinlip/'
      --n_class=1000
      --dataset='lrw1000'
      --border=True
      --mixup=False
      --label_smooth=False
      --se=False
      --visual_backbone='swinlip'
      --num_classes=50 
```

Optional arguments:

- `gpus`: the GPU id used for training
- `lr`: learning rate. By default, we automatically applied the [Linear Scale Rule](https://arxiv.org/abs/1706.02677) in code (e.g., lr=3e-4 for 4 GPUs x 32 video/gpu and lr=1.2e-3 for 8 GPUs x 128 video/gpu). We recommend lr=3e-4 for 32 video/gpu when training from scratch. You need to modify the learning rate based on your setting.
- `batch_size`: batch size
- `num_workers`: the number of processes used for data loading
- `max_epoch`: the maximum epochs in training
- `test`: The test mode. When using this mode, the program will only test once and exit.
- `weights`(optional): The path of pre-trained weight. If this option is specified, the model will load the pre-trained weights by the given location.
- `save_prefix`: the save prefix of model parameters
- `n_class`: the number of total word classes
- `dataset`: the dataset used for training and testing, only `lrw` and `lrw1000` are supported.
- `border`:  use word boundary indicated variable for training and testing
- `mixup`: use mixup in training
- `label_smooth`: use label_smooth in training
- `se`: use se module in ResNet-18
- `visual_backone`:choose your visual network
- `num_classes`:if you use smaller dataset, you should set a smaller num_classes

More training details and setting can be found in [our paper](https://arxiv.org/abs/2011.07557). We plan to include more pretrained models in the future.

# Dependencies

- PyTorch 1.6
- opencv-python
- TurboJPEG and [PyTurboJPEG](https://github.com/lilohuang/PyTurboJPEG)


## Modification
Based on the code of learn-an-effective-lip-reading-model-without-pains, reproduct the code of SwinLip: An Efficient Visual Speech Encoder for Lip Reading Using Swin Transformer.



