import torch
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
import torch.nn as nn
import torch.distributed as dist
from loss_functions.nt_xent import NTXentLoss
import os
import shutil
import sys
import pickle
from segment_anything import sam_model_registry, SamPredictor

from datasets.two_dim.NumpyDataLoader import NumpyDataSet
from networks.unet_con import GlobalConUnet, MLP

apex_support = False

import numpy as np

import cv2
from apex import amp

torch.manual_seed(0)


def _save_config_file(model_checkpoints_folder):
    if not os.path.exists(model_checkpoints_folder):
        os.makedirs(model_checkpoints_folder)
        shutil.copy('./config.yaml', os.path.join(model_checkpoints_folder, 'config.yaml'))


class SimCLR(object):

    def __init__(self, config):
        self.config = config
        self.device = self._get_device()
        #os.path.join(save_dir\tensorboard)
        self.writer = SummaryWriter(os.path.join(self.config['save_dir'], 'tensorboard'))
        #初始化NTXentLoss损失函数
        self.nt_xent_criterion = NTXentLoss(self.device, **config['loss'])

        #获取数据集的文件路径
        split_dir = os.path.join(self.config["base_dir"], "splits.pkl")
        data_dir = os.path.join(self.config["base_dir"], "preprocessed")
        print(data_dir)
        #加载数据集的划分
        with open(split_dir, "rb") as f:
            splits = pickle.load(f)
        #获取训练集和验证集的键
        tr_keys = splits[0]['train'] + splits[0]['val'] + splits[0]['test']
        val_keys = splits[0]['val']
        #初始化训练集和验证集的Dataloader
        self.train_loader = NumpyDataSet(data_dir, target_size=self.config["img_size"], batch_size=self.config["batch_size"],
                                         keys=tr_keys, do_reshuffle=True, mode='simclr')
        self.val_loader = NumpyDataSet(data_dir, target_size=self.config["img_size"], batch_size=self.config["val_batch_size"],
                                         keys=val_keys, do_reshuffle=True, mode='simclr')

        print(len(self.train_loader))
        #初始化模型和MLP头部
        # self.model = GlobalConUnet()
        self.model = sam_model_registry[self.config["model_type"]](self.config).to(self.device)
        self.head = MLP(num_class=256)

        #初始化NTXentLoss损失函数
        self.nt_xent_criterion = NTXentLoss(self.device, **config['loss'])

        self.model.to(self.device)
        self.head.to(self.device)

        # 加载预训练模型权重
        self.model = self._load_pre_trained_weights(self.model)
        # 设置优化器
        self.optimizer = torch.optim.Adam(self.model.parameters(), 3e-4, weight_decay=eval(self.config['weight_decay']))

        self.model, self.optimizer = amp.initialize(self.model, self.optimizer, opt_level="O1")
        print("*******Mixed precision with Apex")

        #如果有多个GPU，使用DataParallel进行并行化
        # dist.init_process_group(backend='nccl')
        if torch.cuda.device_count() > 1:
            print("Let's use %d GPUs" % torch.cuda.device_count())
            self.model = nn.DataParallel(self.model)
            self.head = nn.DataParallel(self.head)

    def _get_device(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print("Running on:", device)
        return device

    #实现了SimCLR模型的一个训练步骤
    def _step(self, model, head, xis, xjs, n_iter):

        xis = xis.repeat(1, 3, 1, 1)
        xjs = xjs.repeat(1, 3, 1, 1)

        # get the representations and the projections
        ris = model.module.image_encoder(xis)  # [N,C] 得到representations
        zis = head(ris)  #得到投影向量

        # get the representations and the projections
        rjs = model.module.image_encoder(xjs)  # [N,C]
        zjs = head(rjs)

        #进行归一化
        # normalize projection feature vectors
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)

        #计算损失
        loss = self.nt_xent_criterion(zis, zjs)
        return loss

    def train(self):

        # 创建一个文件夹路径，用于保存训练中的检查点
        model_checkpoints_folder = os.path.join(self.writer.log_dir, 'checkpoints')

        # save config file 提供路径用于保存config文件
        _save_config_file(model_checkpoints_folder)

        # 初始化迭代计数器、验证迭代计数器和最佳验证损失
        n_iter = 0
        valid_n_iter = 0
        best_valid_loss = np.inf

        # 创建一个学习率调度器，使用余弦退火调整学习率。
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=len(self.train_loader), eta_min=0,
                                                                    last_epoch=-1)

        for epoch_counter in range(self.config['epochs']):
            print("=====Training Epoch: %d =====" % epoch_counter)
            for i, (xis, xjs) in enumerate(self.train_loader):

                for n, value in self.model.module.image_encoder.named_parameters():
                    if "Adapter" in n:
                        value.requires_grad = True
                    else:
                        value.requires_grad = False

                # 梯度清零
                self.optimizer.zero_grad()
                # 将数据移动到设备上，同时去除维度0（1,8,1,64,64）
                xis = xis['data'][0].float().to(self.device)
                xjs = xjs['data'][0].float().to(self.device)

                #  计算损失，调用了 _step 函数。
                loss = self._step(self.model, self.head, xis, xjs, n_iter)
                # 如果符合条件，将训练损失写入TensorBoard
                if n_iter % self.config['log_every_n_steps'] == 0:
                    self.writer.add_scalar('train_loss', loss, global_step=n_iter)
                    print("Train:[{0}][{1}][{2}] loss: {loss:.4f}".format(epoch_counter, i, len(self.train_loader),
                                                                          loss=loss.item()))
                # 反向传播，更新模型参数，迭代计数器加一
                with amp.scale_loss(loss, self.optimizer) as scaled_loss:
                    scaled_loss.backward(retain_graph=False)
                self.optimizer.step()
                n_iter += 1

            print("===== Validation =====")
            # validate the model if requested 如果符合条件，进行验证
            if epoch_counter % self.config['eval_every_n_epochs'] == 0:
                # 验证模型的函数，返回验证损失
                valid_loss = self._validate(self.val_loader)
                print("Val:[{0}] loss: {loss:.4f}".format(epoch_counter, loss=valid_loss))
                # 如果验证损失更好，保存模型。
                if valid_loss < best_valid_loss:
                    # save the model weights
                    best_valid_loss = valid_loss
                    torch.save(self.model.state_dict(), os.path.join(self.config['save_dir'],
                                                                     'b_{}_model.pth'.format(self.config["batch_size"])))
                # 将验证损失写入TensorBoard。
                self.writer.add_scalar('validation_loss', valid_loss, global_step=valid_n_iter)
                valid_n_iter += 1

            # warmup for the first 10 epochs 学习率调度，前10个周期使用余弦退火。
            if epoch_counter >= 10:
                scheduler.step()
            # 将学习率写入TensorBoard。
            self.writer.add_scalar('cosine_lr_decay', scheduler.get_lr()[0], global_step=n_iter)

    def _load_pre_trained_weights(self, model):
        try:
            checkpoints_folder = os.path.join('./runs', self.config['fine_tune_from'], 'checkpoints')
            state_dict = torch.load(os.path.join(checkpoints_folder, 'model.pth'))
            model.load_state_dict(state_dict)
            print("Loaded pre-trained model with success.")
        except FileNotFoundError:
            print("Pre-trained weights not found. Training from scratch.")

        return model

    def _validate(self, valid_loader):

        # validation steps
        with torch.no_grad():
            self.model.eval()

            valid_loss = 0.0
            counter = 0
            for (xis, xjs) in valid_loader:
                xis = xis['data'][0].float().to(self.device)
                xjs = xjs['data'][0].float().to(self.device)

                loss = self._step(self.model, self.head, xis, xjs, counter)
                valid_loss += loss.item()
                counter += 1
            valid_loss /= counter
        return valid_loss
