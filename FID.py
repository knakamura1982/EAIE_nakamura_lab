import os
import cv2
import torch
import torchvision
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy import linalg
from scipy.special import softmax
from torch.utils.data import Dataset, DataLoader
from torchvision.models.feature_extraction import create_feature_extractor


# 整数 i を n 次元の one-hot 表現に変換
def __to_one_hot__(i, n):
    a = np.zeros(n, dtype=np.int32)
    a[i] = 1
    return a

# カテゴリカルデータのリストを整数値（np.int32）のリストに変換する関数
def __to_numerical__(cat_data, one_hot=False, fdict=None):

    # まず, データ値の種類数を求めておく
    s = sorted(set(cat_data))
    n = len(s)

    # 次に，正引き／逆引き辞書を作る
    if fdict is None:
        if one_hot:
            forward_dict = {item:__to_one_hot__(i, n) for i, item in enumerate(s)}
        else:
            forward_dict = {item:i for i, item in enumerate(s)}
    else:
        forward_dict = fdict
    reverse_dict = [s[i] for i in range(n)]

    # 変換
    data = np.asarray(list(map(forward_dict.get, cat_data)), dtype=np.int32)

    return data, forward_dict, reverse_dict


# 配列 arr から target_indices で指定された番号のみを抜き出す
def __extract__(arr, target_indices):
    return_value = [item for i, item in enumerate(arr) if i in target_indices]
    if type(arr) == np.ndarray:
        return np.asarray(return_value, dtype=arr.dtype)
    elif type(arr) == torch.tensor:
        return torch.tensor(return_value, dtype=arr.dtype, device=arr.device)
    else:
        return return_value


# データセット読込用のクラス
#   - filename: 読み込む csv ファイルのファイルパス
#   - items: データとして読み込む列の項目名
#   - dtypes: データの型（ 'float', 'label', 'one-hot', 'image' のいずれか）
#   - target_indices: 読み込み対象とするインデックスの集合（Noneの場合は全データを読み込む. デフォルトではNone）
#   - fdicts: カテゴリデータを整数値に変換するための正引き辞書（Noneの場合は自動作成）
#   - dirname: データ型が 'image' のとき, ファイル名の先頭に付加するディレクトリ名を指定するのに使用
#   - img_mode: データ型が 'image' のとき, カラー画像か否かを指定するのに使用（ 'color' か 'grayscale' のいずれか）
#   - img_range: データ型が 'image' のとき, 画素値をどの範囲の値に正規化するか（ [0, 1] または [-1, 1] を想定しているが，それ以外の範囲も指定可能）
#   - img_transform: データ型が 'image' のとき, 前処理として使用する Transform オブジェクト
class CSVBasedDataset(Dataset):

    # コンストラクタ
    def __init__(self, filename, items, dtypes, target_indices=None, fdicts=None, dirname='./', img_mode='', img_range=[0, 1], img_transform=None):
        super(CSVBasedDataset, self).__init__()

        self.dtypes = dtypes
        self.dirname = dirname
        self.img_range = img_range
        self.img_range_coeff = (self.img_range[1] - self.img_range[0]) / 255
        self.img_transform = img_transform
        if img_mode == 'color':
            self.img_mode = torchvision.io.image.ImageReadMode.RGB
        elif img_mode == 'grayscale':
            self.img_mode = torchvision.io.image.ImageReadMode.GRAY
        else:
            self.img_mode = torchvision.io.image.ImageReadMode.UNCHANGED

        # csv ファイルを読み込む
        df = pd.read_csv(filename)

        # items で指定された列のみをメンバ変数に保存
        self.data = []
        self.forward_dicts = []
        self.reverse_dicts = []
        for i in range(len(items)):
            fd = None
            rd = None
            if dtypes[i] == 'float':
                X = torch.tensor(df[items[i]].values, dtype=torch.float32, device='cpu')
            elif dtypes[i] == 'label':
                if type(items[i]) is list:
                    X = []
                    fd = []
                    rd = []
                    j = 0
                    for item in items[i]:
                        if fdicts is None:
                            X_temp, fd_temp, rd_temp = __to_numerical__(df[item].to_list(), one_hot=False)
                        else:
                            X_temp, fd_temp, rd_temp = __to_numerical__(df[item].to_list(), one_hot=False, fdict=fdicts[i][j])
                        X.append(X_temp)
                        fd.append(fd_temp)
                        rd.append(rd_temp)
                        j += 1
                    X = np.concatenate(X, axis=1)
                else:
                    if fdicts is None:
                        X, fd, rd = __to_numerical__(df[items[i]].to_list(), one_hot=False)
                    else:
                        X, fd, rd = __to_numerical__(df[items[i]].to_list(), one_hot=False, fdict=fdicts[i])
                X = torch.tensor(X, dtype=torch.long, device='cpu')
            elif dtypes[i] == 'one-hot':
                if type(items[i]) is list:
                    X = []
                    fd = []
                    rd = []
                    j = 0
                    for item in items[i]:
                        if fdicts is None:
                            X_temp, fd_temp, rd_temp = __to_numerical__(df[item].to_list(), one_hot=True)
                        else:
                            X_temp, fd_temp, rd_temp = __to_numerical__(df[item].to_list(), one_hot=True, fdict=fdicts[i][j])
                        X.append(X_temp)
                        fd.append(fd_temp)
                        rd.append(rd_temp)
                        j += 1
                    X = np.concatenate(X, axis=1)
                else:
                    if fdicts is None:
                        X, fd, rd = __to_numerical__(df[items[i]].to_list(), one_hot=True)
                    else:
                        X, fd, rd = __to_numerical__(df[items[i]].to_list(), one_hot=True, fdict=fdicts[i])
                X = torch.tensor(X, dtype=torch.float32, device='cpu')
            elif dtypes[i] == 'image':
                X = df[items[i]].to_list()
            else:
                continue
            if target_indices is not None:
                X = __extract__(X, target_indices)
            self.data.append(X)
            self.forward_dicts.append(fd)
            self.reverse_dicts.append(rd)

        # データセットサイズ（データ数）を記憶しておく => int型のメンバ変数 len に保存
        self.len = len(self.data[0])

    # データセットサイズを返却する関数
    def __len__(self):
        return self.len

    # index 番目のデータを返却する関数
    # データローダは，この関数を必要な回数だけ呼び出して，自動的にミニバッチを作成してくれる
    def __getitem__(self, index):
        single_data = []
        for i in range(len(self.data)):
            if self.dtypes[i] == 'image':
                # 実際に画像ファイルを読み込み，画素値を正規化する
                x = torchvision.io.read_image(os.path.join(self.dirname, self.data[i][index]), mode=self.img_mode)
                x = x * self.img_range_coeff + self.img_range[0]
                if self.img_transform is not None:
                    x = self.img_transform(x)
            else:
                x = self.data[i][index]
            single_data.append(x)
        if len(self.data) == 1:
            return single_data[0]
        else:
            return tuple(single_data)


# 画素値の範囲を [-1, 1] から [0, 1] に変更
def to_sigmoid_image(img):
    return 0.5 * (img + 1)


# 複数枚の画像を個別に保存する処理を実行するクラス
#   - root, dirname: 保存先のディレクトリパス（ root/dirname/ 以下に画像が保存される）
#   - root, listname: 保存した画像のファイルリストのパス（ root/listname に画像ファイルリストが自動作成される）
#   - mode: 保存対象のテンソルの値域が概ね [0, 1] であれば mode=='sigmoid' を，概ね [-1, 1] であれば mode=='tanh' を指定する
#   - ext: 画像ファイルの拡張子として使用したい文字列（デフォルトでは png）
class ImagesetWriter:
    def __init__(self, root='./', dirname='images', listname='image_list.csv', ext='png'):
        self.ext = ext
        self.root = root
        self.dirname = dirname
        self.listname = listname
        self.curr_index = 0
        os.makedirs(os.path.join(root, dirname), exist_ok=True)
        self.f = open(os.path.join(root, listname), 'w')
        print('File Path', file=self.f)
    def __del__(self):
        self.f.close()
    def __call__(self, data, mode='sigmoid'):
        if mode == 'sigmoid':
            data = torch.clamp(data, min=0.0, max=1.0).to('cpu').detach()
        elif mode == 'tanh':
            data = to_sigmoid_image(torch.clamp(data, min=-1.0, max=1.0)).to('cpu').detach()
        else:
            raise NotImplementedError()
        data = (255 * data.numpy().transpose(0, 2, 3, 1)).astype(np.uint8)
        for i in range(len(data)):
            if data.shape[3] == 3:
                cv2.imwrite(os.path.join(self.root, self.dirname, '{0:07}.{1}'.format(self.curr_index, self.ext)), cv2.cvtColor(data[i], code=cv2.COLOR_RGB2BGR))
            else:
                cv2.imwrite(os.path.join(self.root, self.dirname, '{0:07}.{1}'.format(self.curr_index, self.ext)), data[i])
            print(os.path.join(self.dirname, '{0:07}.{1}'.format(self.curr_index, self.ext)).replace('\\', '/'), file=self.f)
            self.curr_index += 1


# Frechet Inception Distance を計算するクラス
class FID:

    # 特徴量抽出
    def __get_features(self, dataloader):
        features = None
        self.extractor.to(self.device)
        for X in tqdm(dataloader):
            with torch.inference_mode():
                if self.preprocess is not None:
                    X = self.preprocess(X)
                X = X.to(self.device)
                Y = torch.squeeze(self.extractor(X)['feature']) if self.inception_flag else self.extractor(X)
            if features is None:
                features = Y.to('cpu').detach().numpy()
            else:
                features = np.concatenate([features, Y.to('cpu').detach().numpy()], axis=0)
        self.extractor.to('cpu')
        return features

    # Inception Scoreの計算
    def calc_inception_score(self, features):
        marginal_dist = np.mean(features, axis=0, keepdims=True)
        kl_div = np.log(features + 1e-16) - np.log(marginal_dist + 1e-16)
        IS_score = np.exp(np.mean(np.sum(features * kl_div, axis=1), axis=0))
        return IS_score

    # コンストラクタ
    def __init__(self,
                 device, # 使用するデバイス
                 img_range = [0, 1], # 画像の画素値の範囲（feature_extractor_model=None の場合はデフォルト値を使用すること）
                 img_transform = None, # 特徴抽出器に画像を入力する際の前処理（feature_extractor_model=None の場合は無視される）
                 feature_extractor_model = None, # 特徴抽出器として使用するモデル（None の場合は inception-v3 を使用）
                 batch_size = 128, # バッチサイズ（一度に処理する画像の枚数）
    ):
        self.device = device
        self.img_range = img_range
        self.batch_size = batch_size

        # 特徴抽出器の用意
        if feature_extractor_model is None:
            self.inception_flag = True
            inception = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
            self.extractor = create_feature_extractor(inception, {'avgpool': 'feature'})
            self.preprocess = torchvision.transforms.Compose([
                torchvision.transforms.Resize(299, antialias=True),
                torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.inception_flag = False
            self.extractor = feature_extractor_model
            self.preprocess = img_transform
        self.extractor.eval()

    # FID計算を実行
    def __call__(self,
                 real_image_list, # Real画像ファイルのリスト
                 real_image_item, # Real画像リストにおける読み出し対象列の項目名
                 real_image_dir,  # Real画像ファイルの保存先ディレクトリ
                 fake_image_list, # Fake画像ファイルのリスト
                 fake_image_item, # Fake画像リストにおける読み出し対象列の項目名
                 fake_image_dir,  # Fake画像ファイルの保存先ディレクトリ
                 calc_IS = False,
    ):
        # Real画像リストのデータセット化
        real_dataset = CSVBasedDataset(
            filename = real_image_list,
            items = [real_image_item],
            dtypes = ['image'],
            dirname = real_image_dir,
            img_range = self.img_range,
        )

        # Fake画像リストのデータセット化
        fake_dataset = CSVBasedDataset(
            filename = fake_image_list,
            items = [fake_image_item],
            dtypes = ['image'],
            dirname = fake_image_dir,
            img_range = self.img_range,
        )

        # 画像リストのデータローダー化
        real_dataloader = DataLoader(real_dataset, batch_size=self.batch_size, shuffle=False, pin_memory=False)
        fake_dataloader = DataLoader(fake_dataset, batch_size=self.batch_size, shuffle=False, pin_memory=False)

        # Real画像から特徴量を抽出
        real_features = self.__get_features(real_dataloader)
        fake_features = self.__get_features(fake_dataloader)

        # 画像の特徴量の平均と分散を求める
        real_m = np.mean(real_features, axis=0)
        fake_m = np.mean(fake_features, axis=0)
        real_v = np.cov(real_features, rowvar=False)
        fake_v = np.cov(fake_features, rowvar=False)

        # FIDを求める
        diff = real_m - fake_m
        covmean, _ = linalg.sqrtm(real_v.dot(fake_v), disp=False)
        tr_covmean = np.trace(covmean)
        FID_score = diff.dot(diff) + np.trace(real_v) + np.trace(fake_v) - 2 * tr_covmean

        if calc_IS:
            # 参考までに inception score も求める
            IS_score = self.calc_inception_score(softmax(fake_features, axis=1))
            return FID_score, IS_score
        else:
            return FID_score
