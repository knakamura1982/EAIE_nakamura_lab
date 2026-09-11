import os
import torch
import torchvision
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Dataset
from matplotlib import cm
from typing import Optional


# D次元ベクトルをチャンネル数 C, 縦幅 H, 横幅 W の特徴マップに変換する層
#   - D: 入力ベクトルの次元数
#   - C: 出力特徴マップのチャンネル数
#   - H: 出力特徴マップの縦幅
#   - W: 出力特徴マップの横幅
class Reshape(nn.Module):

    def __init__(self, D:int, C:int, H:int, W:int):
        super().__init__()
        self.reshape_conv = nn.ConvTranspose2d(in_channels=D, out_channels=C, kernel_size=(H, W), stride=1, padding=0)
        self.D = D

    def forward(self, x:torch.tensor) -> torch.tensor:
        h = self.reshape_conv(x.reshape((-1, self.D, 1, 1)))
        return h


# VAE用の損失関数の定義
class VAELoss(nn.Module):

    def __init__(self, alpha:float=0.1):
        super(VAELoss, self).__init__()
        self.alpha = alpha

    def forward(self, x_reconstruted:torch.tensor, x_input:torch.tensor, mu:torch.tensor, lnvar:torch.tensor) -> torch.tensor:
        rec = torch.mean(torch.abs(x_reconstruted - x_input))
        kl = -0.5 * torch.mean(1 + lnvar - mu**2 - torch.exp(lnvar))
        return rec + self.alpha * kl


# GAN用の損失関数
class GANLoss(nn.Module):

    def __init__(self, label_smoothing=True, use_sigmoid=True):
        super(GANLoss, self).__init__()
        if use_sigmoid:
            self.bce = nn.BCEWithLogitsLoss()
        else:
            self.bce = nn.BCELoss()
        self.a = 0.9 if label_smoothing else 1.0

    def G_loss(self, y):
        gt = torch.ones_like(y).to(y.device)
        return self.bce(y, gt)

    def D_loss(self, y, as_real=True):
        if as_real:
            gt = self.a * torch.ones_like(y).to(y.device)
        else:
            gt = torch.zeros_like(y).to(y.device)
        return self.bce(y, gt)

    def forward(self, y, as_real=True):
        return self.D_loss(y, as_real)


# MNISTデータセット読み込みクラス
class MNIST32Dataset(Dataset):

    @staticmethod
    def _make_dict(label_list:list) -> dict:
        label_dict = {}
        for i, lab in enumerate(sorted(set(label_list))):
            label_dict[lab] = i
        return label_dict

    # コンストラクタ
    def __init__(self, dataset_csv:str, data_dir:str, data_item:str, label_item:Optional[str]=None):
        super().__init__()
        df = pd.read_csv(dataset_csv)
        filenames = df[data_item].to_list()
        self.images = []
        for name in filenames:
            img = torchvision.io.read_image(os.path.join(data_dir, name), torchvision.io.ImageReadMode.GRAY)
            img = img.to(torch.float32) / 127.5 - 1 # 画素値の範囲が [-1, 1] となるように正規化
            self.images.append(img)
        if label_item is not None:
            label_list = df[label_item]
            self.label_dict = self._make_dict(label_list)
            self.labels = torch.tensor(np.asarray([self.label_dict[lab] for lab in label_list]))
        else:
            self.labels = None
        self.len = len(self.images)

    # データセットサイズを返却する関数
    def __len__(self) -> int:
        return self.len

    # index 番目のデータを返却する関数
    # データローダは，この関数を必要な回数だけ呼び出して，自動的にミニバッチを作成してくれる
    def __getitem__(self, index:int) -> torch.tensor:
        if self.labels is None:
            return self.images[index]
        else:
            return self.images[index], self.labels[index]


# MNISTデータセットを平坦化して読み込むクラス
class FlattenMNIST32Dataset(MNIST32Dataset):

    # コンストラクタ
    def __init__(self, dataset_csv:str, data_dir:str, data_item:str, label_item:Optional[str]=None):
        super().__init__(dataset_csv, data_dir, data_item, label_item)
        self.images = [self.images[i].reshape(-1) for i in range(self.len)]


# 画像表示用関数
#   - data: 表示対象データ（バッチサイズxチャンネル数x縦幅x横幅の 4 次元テンソル, 画素値は 0～1 に正規化されていることを想定）
#   - num: 表示する画像の枚数
#   - num_per_row: 1行あたりの表示枚数（デフォルトでは sqrt(num) くらい）
#   - title: 表示用ウィンドウのタイトル
#   - sec: 何秒間表示するか（ 0 以下の場合は「閉じる」ボタンが押されるまで継続表示，デフォルトでは 0 ）
#   - save_fig: True なら表示結果をファイルにも保存する（デフォルトでは False ）
#   - save_only: True ならファイルに保存するだけで表示しない（デフォルトでは False ）
#   - save_dir: ファイルに保存する場合の保存先ディレクトリ（デフォルトではプログラムの実行ディレクトリになる）
def show_images(data:torch.tensor, num:int, num_per_row:int=0, title:str='no_title', sec:float=0, save_fig:bool=False, save_only:bool=False, save_dir:str='./'):
    if num_per_row <= 0:
        num_per_row = int(np.ceil(np.sqrt(num)))
    data = np.asarray(data)
    data = (255 * np.minimum(np.ones(data.shape), np.maximum(np.zeros(data.shape), data))).astype(np.uint8)
    n_total = min(data.shape[0], num) # 保存するデータの総数
    n_rows = int(np.ceil(n_total / num_per_row)) # 保存先画像においてデータを何行に分けて表示するか
    plt.figure(title, figsize=(1 + num_per_row * data.shape[3] / 128, 1 + n_rows * data.shape[2] / 128))
    plt.subplots_adjust(left=0.04, right=0.96, bottom=0.04, top=0.96)
    for i in range(0, n_total):
        plt.subplot(n_rows, num_per_row, i+1)
        plt.axis('off')
        plt.imshow(data[i].transpose(1, 2, 0), cmap=cm.gray, interpolation='nearest', vmin=0, vmax=255)
    if save_fig or save_only:
        plt.savefig(os.path.join(save_dir, title + '.png'), bbox_inches='tight')
    if not save_only:
        if sec <= 0:
            plt.show()
        else:
            plt.pause(sec)
    plt.close()
