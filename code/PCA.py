#!/usr/bin/env python3
"""
修改版 GLY_PCA_preprocess.py —— 使用 z-score 标准化代替 StandardScaler

更新内容：
- 原 smooth_and_normalize() 函数中删除 sklearn.preprocessing.StandardScaler
- 改为手动 z-score 标准化：(x - mean) / std
"""

import os
import glob
import argparse
from collections import Counter

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def find_column(cols, keywords):
    cols_lower = [c.lower() for c in cols]
    for kw in keywords:
        for i, c in enumerate(cols_lower):
            if kw in c:
                return cols[i]
    return None


def read_spectrum(csv_path, header_row_index=14):
    try:
        df = pd.read_csv(csv_path, header=header_row_index, engine='python', encoding='utf-8', sep=None)
    except Exception:
        df = pd.read_csv(csv_path, header=header_row_index, engine='python', encoding='gbk', sep=None)

    raman_col = find_column(df.columns, ['raman', 'shift'])
    raw_col = find_column(df.columns, ['raw', 'intensity', 'count', 'counts'])

    if raman_col is None or raw_col is None:
        raise ValueError(f"Cannot find Raman/Raw columns in {csv_path}. Columns found: {list(df.columns)}")

    raman = pd.to_numeric(df[raman_col], errors='coerce')
    raw = pd.to_numeric(df[raw_col], errors='coerce')
    mask = (~raman.isna()) & (~raw.isna())
    return raman[mask].values, raw[mask].values


def align_spectra(spectra):
    if not spectra:
        raise ValueError('No valid spectra to align.')

    # 使用最常见长度的光谱作为参考轴
    lens = [len(s[0]) for s in spectra]
    most_common_length = max(set(lens), key=lens.count)
    ref_axis = None
    for r, _ in spectra:
        if len(r) == most_common_length:
            ref_axis = r
            break
    if ref_axis is None:
        ref_axis = spectra[0][0]

    raws = []
    for r, raw in spectra:
        raw_interp = np.interp(ref_axis, r, raw)
        raws.append(raw_interp)
    return ref_axis, np.vstack(raws)


def smooth_and_normalize(raw_matrix, window_length=11, polyorder=3):
    """平滑 + z-score 标准化"""
    n_samples, n_points = raw_matrix.shape
    if window_length >= n_points:
        window_length = max(3, n_points - 1 if (n_points - 1) % 2 == 1 else n_points - 2)
    if window_length % 2 == 0:
        window_length += 1

    smoothed = np.empty_like(raw_matrix)
    for i in range(n_samples):
        smoothed[i, :] = savgol_filter(raw_matrix[i, :], window_length=window_length, polyorder=polyorder)

    # 手动实现 z-score 标准化
    mean = np.mean(smoothed, axis=0)
    std = np.std(smoothed, axis=0, ddof=0)
    std[std == 0] = 1e-8  # 防止除零
    normalized = (smoothed - mean) / std

    return normalized


def run_pca(data_matrix, n_components=None):
    pca = PCA(n_components=n_components, random_state=42)
    scores = pca.fit_transform(data_matrix)
    return pca, scores


def plot_pca_2d(scores, labels, out_path='pca_2d.png'):
    plt.figure(figsize=(8, 6))
    labels = np.array(labels)
    for lab in np.unique(labels):
        mask = labels == lab
        plt.scatter(scores[mask, 0], scores[mask, 1], label=str(lab), alpha=0.8)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title('PCA: PC1 vs PC2')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_pca_3d(scores, labels, out_path='pca_3d.png'):
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    labels = np.array(labels)
    for lab in np.unique(labels):
        mask = labels == lab
        ax.scatter(scores[mask, 0], scores[mask, 1], scores[mask, 2], label=str(lab), s=30)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_zlabel('PC3')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main(data_dir='D:/ZHR/2025年/GLY', header_row_index=14, sg_window=11, sg_poly=3, n_pca=None):
    spectra = []
    labels = []

    subfolders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))]
    if not subfolders:
        raise ValueError(f'未在 {data_dir} 中找到任何子文件夹。')

    for label in sorted(subfolders, key=lambda x: int(x) if x.isdigit() else x):
        folder = os.path.join(data_dir, label)
        csv_files = glob.glob(os.path.join(folder, '*.csv'))
        if not csv_files:
            print(f"⚠️ 文件夹 {folder} 中无 CSV 文件。")
            continue
        for f in csv_files:
            try:
                raman, raw = read_spectrum(f, header_row_index)
                if len(raman) > 10:  # 跳过异常短文件
                    spectra.append((raman, raw))
                    labels.append(label)
            except Exception as e:
                print(f"❌ 读取失败 {f}: {e}")

    if not spectra:
        raise ValueError(f"在 {data_dir} 中没有成功读取的光谱数据。")

    raman_axis, raw_matrix = align_spectra(spectra)
    print(f"已对齐 {len(spectra)} 条光谱，每条 {len(raman_axis)} 点。")

    processed = smooth_and_normalize(raw_matrix, window_length=sg_window, polyorder=sg_poly)
    pca, scores = run_pca(processed, n_components=n_pca)

    explained = pca.explained_variance_ratio_
    cum_explained = np.cumsum(explained)
    evr_table = pd.DataFrame({
        'PC': [f'PC{i+1}' for i in range(len(explained))],
        'ExplainedVarianceRatio': explained,
        'Cumulative': cum_explained
    })
    print('\n主成分贡献率表:')
    print(evr_table)
    evr_table.to_csv('pca_explained_variance_ratio.csv', index=False, encoding='utf-8-sig')

    plot_pca_2d(scores, labels)
    if scores.shape[1] >= 3:
        plot_pca_3d(scores, labels)

    print('\n各类别样本数:')
    for k, v in Counter(labels).items():
        print(f'{k}: {v}')

    print('\n分析完成，已保存: pca_2d.png, pca_3d.png, pca_explained_variance_ratio.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='D:/ZHR/2025年/GLY')
    parser.add_argument('--header_row', type=int, default=15)
    args = parser.parse_args()

    main(data_dir=args.data_dir, header_row_index=args.header_row - 1)
