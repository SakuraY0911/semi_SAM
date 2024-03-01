import torch
import numpy as np


class NTXentLoss(torch.nn.Module):

    def __init__(self, device, temperature, use_cosine_similarity):
        super(NTXentLoss, self).__init__()
        self.temperature = temperature#温度
        self.device = device#设备
        self.softmax = torch.nn.Softmax(dim=-1)#dim=-1，在最内的维度上进行计算，结果相加等于1
        self.similarity_function = self._get_similarity_function(use_cosine_similarity)#定义计算相似度的函数
        self.criterion = torch.nn.CrossEntropyLoss(reduction="sum")#交叉熵损失函数

    #获取相似度函数
    def _get_similarity_function(self, use_cosine_similarity):
        #余弦相似度
        if use_cosine_similarity:
            self._cosine_similarity = torch.nn.CosineSimilarity(dim=-1)#在-1维上计算
            return self._cosine_simililarity
        #点积相似度
        else:
            return self._dot_simililarity

    def _get_correlated_mask(self, batch_size):#结果生成一个由四个对角为FALSE的方阵拼成的大方阵，
        diag = np.eye(2 * batch_size)
        l1 = np.eye((2 * batch_size), 2 * batch_size, k=-batch_size)
        l2 = np.eye((2 * batch_size), 2 * batch_size, k=batch_size)
        mask = torch.from_numpy((diag + l1 + l2))
        mask = (1 - mask).type(torch.bool)
        return mask.to(self.device)

    @staticmethod
    def _dot_simililarity(x, y):#余弦相似度
        v = torch.tensordot(x.unsqueeze(1), y.T.unsqueeze(0), dims=2)
        # x shape: (N, 1, C)
        # y shape: (1, 2N, C)
        # v shape: (N, 2N)
        return v

    def _cosine_simililarity(self, x, y):#点积相似度
        # x shape: (N, 1, C)
        # y shape: (1, 2N, C)
        # v shape: (N, 2N)
        v = self._cosine_similarity(x.unsqueeze(1), y.unsqueeze(0))
        return v

    def forward(self, zis, zjs):
        representations = torch.cat([zjs, zis], dim=0) #将正负样本拼接在一起

        similarity_matrix = self.similarity_function(representations, representations) #计算样本之间的相似度矩阵

        #相似度矩阵大概这样 T的位置就是当前样本与负样本的相似度，即zi和zj不是一对的数据
        #     zi1  zi2  zj1  zj2
        #zi1  F     T    F    T
        #zi2  T     F    T    F
        #zj1  F     T    F    T
        #zj2  T     F    T    F

        batch_size = zis.shape[0] #获取批次大小
        mask_samples_from_same_repr = self._get_correlated_mask(batch_size).type(torch.bool) #获取布尔掩码
        # filter out the scores from the positive samples
        l_pos = torch.diag(similarity_matrix, batch_size)#或区域右上角的对角线
        r_pos = torch.diag(similarity_matrix, -batch_size)#获取左下角的对角线
        positives = torch.cat([l_pos, r_pos]).view(2 * batch_size, 1)#拼接并做成列向量

        negatives = similarity_matrix[mask_samples_from_same_repr].view(2 * batch_size, -1)#通过掩码矩阵提取出负样本的相似度

        logits = torch.cat((positives, negatives), dim=1)#将得分拼接在一起
        logits /= self.temperature#除以温度

        # 创建标签，正样本标签为0，并没有参与训练，只是为了满足后续输入要求
        # labels的作用是在计算时取正样本的概率，而这里正样本都在第一列，既下标为0的位置，所以labels全为0不影响计算
        # https://blog.csdn.net/yyhaohaoxuexi/article/details/113824125
        labels = torch.zeros(2 * batch_size).to(self.device).long()
        loss = self.criterion(logits, labels)#计算交叉熵损失

        return loss / (2 * batch_size)#返回归一化后的损失
