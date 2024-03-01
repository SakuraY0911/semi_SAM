from experiments.simclr_experiment import SimCLR
import yaml
import argparse


#设置参数
def parse_option():
    #声明参数
    parser = argparse.ArgumentParser("argument for run segmentation pipeline")

    #数据集
    parser.add_argument("--dataset", type=str, default="hippo")
    #批量大小
    parser.add_argument("--batch_size", type=int, default=16)
    #训练轮次
    parser.add_argument("-e", "--epoch", type=int, default=100)
    #交叉验证中的折数
    parser.add_argument("-f", "--fold", type=int, default=1)

    # 解析命令行参数
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    #获取args
    args = parse_option()
    #根据使用的数据集确定ymal参数文件
    if args.dataset == "mmwhs":
        with open("config_mmwhs.yaml", "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
    elif args.dataset == "hippo":
        with open("config.yaml", "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

    #给config添加新的参数
    config['batch_size'] = args.batch_size
    config['epochs'] = args.epoch
    print(config)

    #实例化SimCLR模型
    simclr = SimCLR(config)
    simclr.train()
