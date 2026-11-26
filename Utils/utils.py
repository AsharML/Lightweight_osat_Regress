import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import glob
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment
import h5py
import pickle
from torch import optim

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment
import umap
import matplotlib.pyplot as plt


game_dict = {'TargetGame':'Balloon_game',
             'SpaceGame':'Space_game','PongGame':'Pong_game','DrawGame':'Draw_game'}
label_list =['baseline','test1','test2']




class Preprocessed_feature(Dataset):
    def __init__(self, logs_dir, feature_dir_unpooled,CLIP_LEN = 16):
        self.log_files = sorted(glob.glob(os.path.join(logs_dir, "*_logs.h5")))
        self.feature_files = sorted(glob.glob(os.path.join(feature_dir_unpooled, "*.npy")))
        # if range1:
        # self.log_files =self.log_files[r1:r2]
        # self.feature_files =self.feature_files[r1:r2]
        # Preload all data into RAM
        self.unpooled_feats_all = []
        self.logs_all = []
        self.persons_all = []
        self.categories_all = []
        self.cumulative_sizes = []
        self.CLIP_LEN=CLIP_LEN

        cumulative = 0
        for log_file, feat_file in zip(self.log_files, self.feature_files):
            with h5py.File(log_file, "r") as f_log:
                num_clips = f_log["logs"].shape[0]
                self.cumulative_sizes.append(num_clips)
                cumulative += num_clips
                
                # Load logs and metadata
                logs = torch.tensor(f_log["logs"][:])  # [N, ...]
                self.logs_all.append(logs)
                
                self.persons_all.append(f_log.attrs["person"])
                self.categories_all.append(f_log.attrs["category"])
                
                # Load pre-extracted features
                unpooled_feats = torch.tensor(np.load(feat_file))  # [N, T, D]
                self.unpooled_feats_all.append(unpooled_feats)

        # Concatenate all data into single tensors
        self.unpooled_feats_all = torch.cat(self.unpooled_feats_all, dim=0)
        self.logs_all = torch.cat(self.logs_all, dim=0)
        self.total_size = cumulative

    def __len__(self):
        return self.total_size

    def __getitem__(self, idx):
        try:
            # Direct indexing into preloaded tensors
            unpooled_feats = self.unpooled_feats_all[idx]
            log = self.logs_all[idx]
            person = self.persons_all[idx // self.cumulative_sizes[0]]  # Approximate mapping
            category = self.categories_all[idx // self.cumulative_sizes[0]]  # Approximate mapping
            return unpooled_feats, log, person, category
        except IndexError as e:
            print(f"Index {idx} out of range: {e}")
            return torch.zeros((self.CLIP_LEN, 768)), torch.zeros((self.CLIP_LEN, 1)), "unknown", "unknown"

def collate_feat(batch):
    unpooled_feats, logs, persons, categories = zip(*batch)
    return torch.stack(unpooled_feats), torch.stack(logs), list(persons), list(categories)




class PreprocessedMultiModalDataset(Dataset):
    def __init__(self, preprocess_dir, logs_dir,clip_len, image_size, perm=None, dtype=torch.float16):
        self.clip_files = []
        if preprocess_dir is not None:
            self.clip_files = sorted(glob.glob(os.path.join(preprocess_dir, "*.h5")))
            if len(self.clip_files) < 1:
                self.clip_files = sorted(glob.glob(os.path.join(preprocess_dir, "*.npy")))
        self.log_files = sorted(glob.glob(os.path.join(logs_dir, "*_logs.h5")))
        
        self.perm = perm
        self.dtype = dtype
        self.clips_all = []
        self.logs_all = []
        self.persons_all = []
        self.categories_all = []
        self.clip_indices_all = []
        self.cumulative_sizes = []
        self.clip_len = clip_len
        self.image_size = image_size

        cumulative = 0
        for clip_file, log_file in zip(self.clip_files, self.log_files) if preprocess_dir else zip([None] * len(self.log_files), self.log_files):
            CLIP_LEN = self.clip_len
            IMG_SIZE = self.image_size
            with h5py.File(log_file, "r") as f_log:
                num_clips = f_log["logs"].shape[0]
                self.cumulative_sizes.append(num_clips)
                cumulative += num_clips

                # Load logs
                logs = torch.tensor(f_log["logs"][:])
                if logs.dtype.is_floating_point:
                    logs = logs.to(self.dtype)
                self.logs_all.append(logs)

                # Metadata
                self.persons_all.append(f_log.attrs["person"])
                self.categories_all.append(f_log.attrs["category"])

            # Load clips only if preprocess_dir is provided
            if preprocess_dir:
                if clip_file.endswith(".h5"):
                    with h5py.File(clip_file, "r") as f_clip:
                        if "clips" in f_clip:
                            clips = torch.tensor(f_clip["clips"][:], dtype=self.dtype)
                            if self.perm is not None:
                                inverse_perm = torch.argsort(self.perm)
                                N, T, C, H, W = clips.shape
                                clips = clips.view(N, T, -1)[:, :, inverse_perm].view(N, T, C, H, W)
                        else:
                            clips = torch.zeros((num_clips, CLIP_LEN, 3, IMG_SIZE, IMG_SIZE), dtype=self.dtype)
                elif clip_file.endswith(".npy"):
                    arr = np.load(clip_file)
                    clips = torch.tensor(arr, dtype=self.dtype)
                self.clips_all.append(clips)
            else:
                # Return empty tensor if no preprocess_dir
                clips = torch.zeros((num_clips, CLIP_LEN, 3, IMG_SIZE, IMG_SIZE), dtype=self.dtype)
                self.clips_all.append(clips)

            # Build clip index ranges
            for i in range(num_clips):
                self.clip_indices_all.append(list(range(i * CLIP_LEN, (i + 1) * CLIP_LEN)))

        self.logs_all = torch.cat(self.logs_all, dim=0)
        # self.clips_all = torch.zeros(len(self.logs_all))
        # Concatenate into big tensors
        if preprocess_dir is not None:
            self.clips_all = torch.cat(self.clips_all, dim=0)
        
        self.total_size = cumulative
    def __len__(self):
        return self.total_size

    def __getitem__(self, idx):
        CLIP_LEN = self.clip_len
        IMG_SIZE = self.image_size
        try:
            clip = self.clips_all[idx]
            log = self.logs_all[idx]

            cumulative = 0
            for i, size in enumerate(self.cumulative_sizes):
                if idx < cumulative + size:
                    person = self.persons_all[i]
                    category = self.categories_all[i]
                    break
                cumulative += size

            clip_indices = self.clip_indices_all[idx]
            return clip, log, person, category, clip_indices
        except IndexError as e:
            print(f"Index {idx} out of range: {e}")
            return (torch.zeros((CLIP_LEN, 3, IMG_SIZE, IMG_SIZE), dtype=self.dtype), 
                    torch.zeros((CLIP_LEN, 1), dtype=self.dtype), "unknown", "unknown", [[0] * CLIP_LEN])
        
def collate_fn(batch):
    clips, logs, persons, categories, clip_indices = zip(*batch)
    return torch.stack(clips), torch.stack(logs), list(persons), list(categories), list(clip_indices)






import os
import torch
import numpy as np
import h5py
import pickle
import pandas as pd
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from scipy import signal
import random
import torchvision.transforms.functional as TF


import plotly.graph_objects as go
from sklearn.decomposition import PCA
import umap
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score, davies_bouldin_score
def evaluate_clustering(y_train, train_preds, train_labels, y_test, test_preds, test_labels):
    results = {}

    # Train set metrics
    if train_preds is not None:
        results["silhouette_train"] = silhouette_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        results["db_index_train"] = davies_bouldin_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        results["ari_train"] = adjusted_rand_score(train_labels, train_preds)
        results["nmi_train"] = normalized_mutual_info_score(train_labels, train_preds)
        # accuracy via Hungarian alignment (since labels may be permuted)
        from scipy.optimize import linear_sum_assignment
        import numpy as np
        D = max(train_preds.max(), train_labels.max()) + 1
        cost_matrix = np.zeros((D, D), dtype=int)
        for i in range(len(train_preds)):
            cost_matrix[train_preds[i], train_labels[i]] += 1
        row_ind, col_ind = linear_sum_assignment(-cost_matrix)
        acc = cost_matrix[row_ind, col_ind].sum() / len(train_preds)
        results["acc_train"] = acc

    # Test set metrics (if cluster preds available)
    if test_preds is not None:
        results["silhouette_test"] = silhouette_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        results["db_index_test"] = davies_bouldin_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        results["ari_test"] = adjusted_rand_score(test_labels, test_preds)
        results["nmi_test"] = normalized_mutual_info_score(test_labels, test_preds)
        D = max(test_preds.max(), test_labels.max()) + 1
        cost_matrix = np.zeros((D, D), dtype=int)
        for i in range(len(test_preds)):
            cost_matrix[test_preds[i], test_labels[i]] += 1
        row_ind, col_ind = linear_sum_assignment(-cost_matrix)
        acc = cost_matrix[row_ind, col_ind].sum() / len(test_preds)
        results["acc_test"] = acc

        # Visualization: 3D scatter plots using PCA and UMAP with Plotly
        

        # PCA reduction to 3D
        if y_test.shape[1] > 3:
            pca = PCA(n_components=3, random_state=42)
            y_test_3d_pca = pca.fit_transform(y_test)
        else:
            y_test_3d_pca = y_test
        # UMAP reduction to 3D
        if y_test.shape[1] > 3:
            umap_3d = umap.UMAP(n_components=3, random_state=42)
            y_test_3d_umap = umap_3d.fit_transform(y_test)
        else:
            y_test_3d_umap = y_test

        # Create 3D scatter plot for PCA
        fig_pca = go.Figure()
        unique_labels = np.unique(test_labels)
        for label in unique_labels:
            mask = test_labels == label
            fig_pca.add_trace(go.Scatter3d(
                x=y_test_3d_pca[mask, 0],
                y=y_test_3d_pca[mask, 1],
                z=y_test_3d_pca[mask, 2],
                mode='markers',
                name=f'Label {label}',
                marker=dict(size=5, opacity=0.6)
            ))
        fig_pca.update_layout(
            title='Test Set Clusters (PCA, Colored by True Labels)',
            scene=dict(
                xaxis_title='Dimension 1' if y_test.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_test.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_test.shape[1] > 3 else 'Feature 3'
            ),
            width=800,
            height=600
        )
        fig_pca.write_html(os.path.join(SAVE_DIR,'test_clusters_pca_3d.html'))

        # Create 3D scatter plot for UMAP
        fig_umap = go.Figure()
        for label in unique_labels:
            mask = test_labels == label
            fig_umap.add_trace(go.Scatter3d(
                x=y_test_3d_umap[mask, 0],
                y=y_test_3d_umap[mask, 1],
                z=y_test_3d_umap[mask, 2],
                mode='markers',
                name=f'Label {label}',
                marker=dict(size=5, opacity=0.6)
            ))
        fig_umap.update_layout(
            title='Test Set Clusters (UMAP, Colored by True Labels)',
            scene=dict(
                xaxis_title='Dimension 1' if y_test.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_test.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_test.shape[1] > 3 else 'Feature 3'
            ),
            width=800,
            height=600
        )
        fig_umap.write_html(os.path.join(SAVE_DIR,'test_clusters_umap_3d.html'))

    return results

def preprocess_and_store_hdf5(
    root_dir, log_dir, person_list, PREPROCESS_DIR, LOGS_DIR,
    IMG_SIZE, CLIP_LEN, name_mapping, game="TargetGame",
    perm=None, log_fps=30, image_fps=30, augment_dir=None, nan_map=None, scale_ind=[20,21]
):
    os.makedirs(PREPROCESS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    if augment_dir:
        os.makedirs(augment_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # ---------- 1. Collect logs for global normalization ----------
    all_logs = []
    g_name = game_dict.get(game,game)  # assumes defined elsewhere

    for person in person_list:
        path = os.path.join(log_dir, f"{g_name}.pkl")
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            log_files = pickle.load(f)

        subfolders = (
            ["baseline", "testblock1", "testblock2"]
            if root_dir is None
            else [f for f in os.listdir(os.path.join(root_dir, person, game))
                  if os.path.isdir(os.path.join(root_dir, person, game, f))]
        )

        for subfolder in subfolders:
            lower_name = subfolder.lower()
            if "baseline" in lower_name:
                category = "baseline"
            elif "testblock1" in lower_name:
                category = "test1"
            elif "testblock2" in lower_name:
                category = "test2"
            else:
                continue

            # Find log file for this person/category
            for file in log_files:
                if (person in file.iloc[0, -1]) and \
                   (label_list.index(category) == file.iloc[0, -2]):
                    log_file = file
                    break
            else:
                continue

            log_df = log_file.iloc[:, :-2]  # drop person/category cols
            feature_cols = log_df.columns[1:]  # drop 'Timestamp'
            all_logs.append(log_df[feature_cols].values)

    # Global stats
    # import numpy as np

    if all_logs:
        all_logs = np.vstack(all_logs)
        
        # 1. Calculate the Median (Q2) for centering
        global_median = np.nanmedian(all_logs, axis=0)
        global_max = np.nanmax(all_logs, axis=0)
        
        # 2. Calculate the 25th percentile (Q1)
        global_q1 = np.nanpercentile(all_logs, 25, axis=0)
        
        # 3. Calculate the 75th percentile (Q3)
        global_q3 = np.nanpercentile(all_logs, 75, axis=0)
        
        # 4. Calculate the Interquartile Range (IQR) for scaling
        global_iqr = global_q3 - global_q1
        
        # 5. Handle the edge case of IQR being zero to prevent division by zero
        # Replace 0s with 1s to make scaling safe (standard practice)
        global_iqr = np.where(global_iqr == 0, 1, global_iqr)

        # Variables for robust scaling are: global_median and global_iqr
    else:
        global_mean = np.zeros((1,))
        global_std = np.ones((1,))
        global_max = np.ones((1,))

    # ---------- 2. Process each person ----------
    for person in tqdm(person_list, desc="Processing persons"):
        anonymized_person = name_mapping.get(person, person)
        g_name = game_dict.get(game,game)

        if root_dir is not None:
            game_path = os.path.join(root_dir, person, game)
            if not os.path.exists(game_path):
                print(f"⚠️ Missing game folder for {person}: {game_path}")
                continue
            subfolders = [f for f in os.listdir(game_path)
                          if os.path.isdir(os.path.join(game_path, f))]
        else:
            subfolders = ["baseline", "testblock1", "testblock2"]

        for subfolder in subfolders:
            lower_name = subfolder.lower()
            if "baseline" in lower_name:
                category = "baseline"
            elif "testblock1" in lower_name:
                category = "test1"
            elif "testblock2" in lower_name:
                category = "test2"
            else:
                continue

            # ---------- 2a. Load images ----------
            image_files = []
            has_images = False
            if root_dir is not None:
                subfolder_path = os.path.join(game_path, subfolder)
                image_files = sorted(
                    glob.glob(os.path.join(subfolder_path, "*.[pj][np][gG]*"))
                )
                if not image_files:
                    print(f"⚠️ No images found in {subfolder_path}")
                else:
                    has_images = True
                    original_fps = 30  # As specified, images collected at 30 fps
                    step = max(1, int(round(original_fps / image_fps)))
                    image_files = image_files[::step]

            # ---------- 2b. Load logs ----------
            path = os.path.join(log_dir, f"{g_name}.pkl")
            if not os.path.exists(path):
                print(f"⚠️ Log file not found for {person}/{category}")
                continue
            with open(path, "rb") as f:
                log_files = pickle.load(f)

            try:
                log_file = [
                    file for file in log_files
                    if (person in file.iloc[0, -1]) and
                       (label_list.index(category) == file.iloc[0, -2])
                ][0]
            except IndexError:
                print(f"⚠️ No matching log for {person}/{category}")
                continue

            log_df = log_file.iloc[:, :-2]  # drop person/category cols
            timestamps = log_df["Timestamp"].values.astype(float)
            feature_values = log_df.drop(columns=["Timestamp"]).values

            # ---------- 2c. Resample logs to log_fps ----------
            # ---------- 2c. Resample logs to log_fps ----------
            if len(timestamps) > 1:
                t_start, t_end = timestamps[0], timestamps[-1]
                num_samples = int(np.floor((t_end - t_start) * log_fps)) + 1
                target_times = np.linspace(t_start, t_end, num_samples)

                resampled_features = np.zeros((len(target_times), feature_values.shape[1]))
                
                for j in range(feature_values.shape[1]):
                    if j in scale_ind:
                        # For scale_ind columns, use max resampling
                        # Create bins for max aggregation
                        bins = np.linspace(t_start, t_end, num_samples + 1)
                        digitized = np.digitize(timestamps, bins)
                        for i in range(len(target_times)):
                            mask = digitized == (i + 1)
                            if np.any(mask):
                                resampled_features[i, j] = np.max(feature_values[mask, j])
                            else:
                                resampled_features[i, j] = 0  # or another default value if needed
                    else:
                        # For other columns, use interpolation
                        resampled_features[:, j] = np.interp(
                            target_times, timestamps, feature_values[:, j]
                        )
            else:
                target_times = timestamps
                resampled_features = feature_values

            # Replace with normalized values, excluding scale_ind columns
            norm_features = np.copy(resampled_features)
            for j in range(resampled_features.shape[1]):
                if j not in scale_ind:
                    norm_features[:, j] = (resampled_features[:, j] - global_median[j]) / global_iqr[j]

            replacement = global_max * 1.5
            if nan_map is not None:
                replacement = global_max * nan_map
            norm_features = np.where(np.isnan(norm_features),
                                     replacement, norm_features)

            # Calculate clip lengths for alignment
            if has_images:
                image_clip_len = CLIP_LEN
                log_clip_len = max(1, int(round(CLIP_LEN * log_fps / image_fps)))
            else:
                image_clip_len = None
                log_clip_len = CLIP_LEN

            # ---------- 2d. Split logs into clips ----------
            log_clips, timestamps_clips = [], []
            for start_idx in range(0, len(target_times), log_clip_len):
                end_idx = min(start_idx + log_clip_len, len(target_times))
                seg_times = target_times[start_idx:end_idx]
                seg_values = norm_features[start_idx:end_idx]

                # Pad to log_clip_len if short
                if len(seg_values) < log_clip_len:
                    pad_len = log_clip_len - len(seg_values)
                    seg_values = np.pad(seg_values,
                                        ((0, pad_len), (0, 0)), mode="edge")
                    seg_times = np.pad(seg_times, (0, pad_len), mode="edge")

                log_clips.append(seg_values)
                timestamps_clips.append(seg_times)

            # ---------- 2e. Save logs ----------
            log_h5_path = os.path.join(LOGS_DIR,
                                       f"{anonymized_person}_{category}_logs.h5")
            with h5py.File(log_h5_path, "w") as f_log:
                f_log.create_dataset("logs", data=np.stack(log_clips, axis=0),
                                     dtype="float32")
                f_log.create_dataset("timestamps",
                                     data=np.stack(timestamps_clips, axis=0),
                                     dtype="float32")
                f_log.attrs["person"] = anonymized_person
                f_log.attrs["category"] = category
                f_log.attrs["num_clips"] = len(log_clips)
                f_log.attrs["clip_len"] = log_clip_len
            print(f"💾 Saved {len(log_clips)} logs for {anonymized_person}/{category}")

            # ---------- 2f. Split images into clips (if available) ----------
            clips = []
            aug_clips = []
            if has_images:
                for start_idx in range(0, len(image_files), image_clip_len):
                    end_idx = min(start_idx + image_clip_len, len(image_files))
                    clip_files = image_files[start_idx:end_idx]
                    if len(clip_files) < image_clip_len:
                        clip_files += [clip_files[-1]] * (image_clip_len - len(clip_files))

                    # Original clip
                    clip = torch.stack([
                        transform(Image.open(f).convert("RGB"))
                        for f in clip_files
                    ])
                    if perm is not None:
                        clip = clip.view(image_clip_len, -1)[:, perm] \
                                 .view(image_clip_len, 3, IMG_SIZE, IMG_SIZE)
                    clips.append(clip.numpy())

                    # Augmented clip if augment_dir provided
                    if augment_dir:
                        # Sample augmentation parameters once per clip
                        cj = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
                        _,brightness_factor, contrast_factor, saturation_factor, hue_factor = cj.get_params(
                            cj.brightness, cj.contrast, cj.saturation, cj.hue
                        )
                        do_flip = random.random() < 0.5
                        rotation_degrees = random.uniform(-10, 10)

                        aug_clip_list = []
                        for f in clip_files:
                            img = Image.open(f).convert("RGB")
                            if do_flip:
                                img = TF.hflip(img)
                            img = TF.rotate(img, rotation_degrees)
                            img = TF.adjust_brightness(img, brightness_factor)
                            img = TF.adjust_contrast(img, contrast_factor)
                            img = TF.adjust_saturation(img, saturation_factor)
                            img = TF.adjust_hue(img, hue_factor)
                            img = TF.resize(img, IMG_SIZE)
                            img = TF.center_crop(img, IMG_SIZE)
                            img = TF.to_tensor(img)
                            img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                            aug_clip_list.append(img)
                        aug_clip = torch.stack(aug_clip_list)
                        if perm is not None:
                            aug_clip = aug_clip.view(image_clip_len, -1)[:, perm] \
                                     .view(image_clip_len, 3, IMG_SIZE, IMG_SIZE)
                        aug_clips.append(aug_clip.numpy())

                # Save original images
                clip_h5_path = os.path.join(PREPROCESS_DIR,
                                            f"{anonymized_person}_{category}.h5")
                with h5py.File(clip_h5_path, "w") as f_clip:
                    f_clip.create_dataset("clips",
                                          data=np.stack(clips, axis=0),
                                          dtype="float32")
                    f_clip.attrs["person"] = anonymized_person
                    f_clip.attrs["category"] = category
                    f_clip.attrs["num_clips"] = len(clips)
                    f_clip.attrs["clip_len"] = image_clip_len
                    f_clip.attrs["img_size"] = IMG_SIZE
                print(f"💾 Saved {len(clips)} clips for {anonymized_person}/{category}")

                # Save augmented images if applicable
                if augment_dir and aug_clips:
                    aug_clip_h5_path = os.path.join(augment_dir,
                                                    f"{anonymized_person}_{category}.h5")
                    with h5py.File(aug_clip_h5_path, "w") as f_aug:
                        f_aug.create_dataset("clips",
                                             data=np.stack(aug_clips, axis=0),
                                             dtype="float32")
                        f_aug.attrs["person"] = anonymized_person
                        f_aug.attrs["category"] = category
                        f_aug.attrs["num_clips"] = len(aug_clips)
                        f_aug.attrs["clip_len"] = image_clip_len
                        f_aug.attrs["img_size"] = IMG_SIZE
                    print(f"💾 Saved {len(aug_clips)} augmented clips for {anonymized_person}/{category}")

class Preprocessed_Aug(Dataset):
    def __init__(self, feature_dir_unpooled, aug_feature_dir, CLIP_LEN=16):
        self.feature_files = sorted(glob.glob(os.path.join(feature_dir_unpooled, "*.npy")))
        self.aug_feature_files = sorted(glob.glob(os.path.join(aug_feature_dir, "*.npy")))
        self.CLIP_LEN = CLIP_LEN

        # Preload all data into RAM
        self.unpooled_feats_all = []
        self.aug_unpooled_feats_all = []
        self.persons_all = []
        self.categories_all = []

        for feat_file, aug_file in zip(self.feature_files, self.aug_feature_files):
            unpooled_feats = torch.tensor(np.load(feat_file))  # [N, T, D]
            aug_unpooled_feats = torch.tensor(np.load(aug_file))  # [N, T, D]
            assert unpooled_feats.shape == aug_unpooled_feats.shape, f"Shape mismatch: {feat_file} and {aug_file}"

            num_clips = unpooled_feats.shape[0]

            # Parse person and category from filename
            base = os.path.basename(feat_file).replace('.npy', '')
            try:
                anonymized_person, category = base.rsplit('_', 1)
            except ValueError:
                anonymized_person = base
                category = 'unknown'

            self.unpooled_feats_all.append(unpooled_feats)
            self.aug_unpooled_feats_all.append(aug_unpooled_feats)
            self.persons_all.extend([anonymized_person] * num_clips)
            self.categories_all.extend([category] * num_clips)

        # Concatenate all data into single tensors
        self.unpooled_feats_all = torch.cat(self.unpooled_feats_all, dim=0)
        self.aug_unpooled_feats_all = torch.cat(self.aug_unpooled_feats_all, dim=0)
        self.total_size = self.unpooled_feats_all.shape[0]

    def __len__(self):
        return self.total_size

    def __getitem__(self, idx):
        try:
            unpooled_feats = self.unpooled_feats_all[idx]
            aug_unpooled_feats = self.aug_unpooled_feats_all[idx]
            person = self.persons_all[idx]
            category = self.categories_all[idx]
            return unpooled_feats, aug_unpooled_feats, person, category
        except IndexError as e:
            print(f"Index {idx} out of range: {e}")
            return torch.zeros((self.CLIP_LEN, 768)), torch.zeros((self.CLIP_LEN, 768)), "unknown", "unknown"

def collate_feat(batch):
    unpooled_feats, aug_unpooled_feats, persons, categories = zip(*batch)
    return torch.stack(unpooled_feats), torch.stack(aug_unpooled_feats), list(persons), list(categories)


import plotly.graph_objects as go
from sklearn.decomposition import PCA
import umap
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.cluster import KMeans
import os
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd

def clustering_accuracy(preds, labels):
    D = max(preds.max(), labels.max()) + 1
    cost_matrix = np.zeros((D, D), dtype=int)
    for i in range(len(preds)):
        cost_matrix[preds[i], labels[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    return cost_matrix[row_ind, col_ind].sum() / len(preds)

def compute_gini(true_labels, cluster_preds):
    unique_preds = np.unique(cluster_preds)
    gini_sum = 0.0
    total = len(cluster_preds)
    for p in unique_preds:
        mask = cluster_preds == p
        cluster_size = np.sum(mask)
        if cluster_size == 0:
            continue
        class_counts = np.bincount(true_labels[mask])
        probs = class_counts / cluster_size
        gini = 1 - np.sum(probs ** 2)
        gini_sum += gini * cluster_size
    return gini_sum / total if total > 0 else None


import plotly.graph_objects as go
import plotly.io as pio
from sklearn.decomposition import PCA
import umap
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.cluster import KMeans
import os
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import re

def clustering_accuracy(preds, labels):
    D = max(preds.max(), labels.max()) + 1
    cost_matrix = np.zeros((D, D), dtype=int)
    for i in range(len(preds)):
        cost_matrix[preds[i], labels[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    return cost_matrix[row_ind, col_ind].sum() / len(preds)

def compute_gini(true_labels, cluster_preds):
    unique_preds = np.unique(cluster_preds)
    gini_sum = 0.0
    total = len(cluster_preds)
    for p in unique_preds:
        mask = cluster_preds == p
        cluster_size = np.sum(mask)
        if cluster_size == 0:
            continue
        class_counts = np.bincount(true_labels[mask])
        probs = class_counts / cluster_size
        gini = 1 - np.sum(probs ** 2)
        gini_sum += gini * cluster_size
    return gini_sum / total if total > 0 else None


def evaluate_clustering(method_name, save_folder, outputs1, outputs2, comp_file, comp_cols, results_dir, name_mapping, n_clusters=3):
    os.makedirs(save_folder, exist_ok=True)
    label_dict = {0: 'Basline', 1: 'Test1', 2: 'Test2'}
    clustering_results = {}
    y_train, train_preds, train_indices, y_test, test_preds, test_indices = outputs1
    labels, persons = outputs2
    train_labels, test_labels = labels[train_indices], labels[test_indices]
    train_persons, test_persons = persons[train_indices], persons[test_indices]

    temp_df = pd.DataFrame({'par': persons, 'Label': labels})
    # 🎯 FIX: Normalize dashes to underscores in temp_df
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)
    # Merge with df to get GPS_equal for matching Par and Label pairs
    if 'Participant' in comp_file.columns:
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: next((value for key, value in name_mapping.items() 
                            if re.search(re.escape(key), str(x), re.IGNORECASE)), None)
        )

    # FIX: Convert dtypes to match temp_df
    comp_file['Label'] = comp_file['Label'].astype('int32')
    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)  # Match temp_df's par dtype

    merged = temp_df.merge(comp_file[['par', 'Label'] + comp_cols], on=['par', 'Label'], how='left')

    # Extract GPS_equal as a 2D array (n_samples, 3)
    GPS_equal = merged[comp_cols].values
    GPS_tr = np.array(GPS_equal[train_indices])
    GPS_ts = np.array(GPS_equal[test_indices])
    
    # Common color and marker dictionaries
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    markers = ['circle', 'square', 'x', 'diamond', 'triangle-down', 'triangle-left', 'triangle-right', 'pentagon', 'star', 'hexagon']
    
    # Create global mapping for consistent colors/markers across all plots
    global_color_dict = {i: colors[i % len(colors)] for i in range(n_clusters)}
    global_marker_dict = {i: markers[i % len(markers)] for i in range(3)}
    
    # Original clustering evaluation
    if train_preds is not None:
        clustering_results['n_k_train'] = len(np.unique(train_preds))
        clustering_results["silhouette_train"] = silhouette_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        clustering_results["db_index_train"] = davies_bouldin_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        clustering_results["acc_train"] = clustering_accuracy(train_preds, train_labels)
        clustering_results["gini_train"] = compute_gini(train_labels, train_preds)

    if test_preds is not None:
        clustering_results['n_k_test'] = len(np.unique(test_preds))
        clustering_results["silhouette_test"] = silhouette_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        clustering_results["db_index_test"] = davies_bouldin_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        clustering_results["acc_test"] = clustering_accuracy(test_preds, test_labels)
        clustering_results["gini_test"] = compute_gini(test_labels, test_preds)

    # PCA-based dimension reduction and clustering
    if y_train.shape[1] > 1:
        n_components = min(10, y_train.shape[1] - 1)
        pca = PCA(n_components=n_components, random_state=42)
        y_train_pca = pca.fit_transform(y_train)
        y_test_pca = pca.transform(y_test)

        kmeans_pca = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        pca_train_preds = kmeans_pca.fit_predict(y_train_pca)
        pca_test_preds = kmeans_pca.predict(y_test_pca)

        clustering_results['n_k_pca_train'] = len(np.unique(pca_train_preds))
        clustering_results["pca_silhouette_train"] = silhouette_score(y_train_pca, pca_train_preds) if len(set(pca_train_preds)) > 1 else None
        clustering_results["pca_db_index_train"] = davies_bouldin_score(y_train_pca, pca_train_preds) if len(set(pca_train_preds)) > 1 else None
        clustering_results["pca_acc_train"] = clustering_accuracy(pca_train_preds, train_labels)
        clustering_results["pca_gini_train"] = compute_gini(train_labels, pca_train_preds)

        clustering_results['n_k_pca_test'] = len(np.unique(pca_test_preds))
        clustering_results["pca_silhouette_test"] = silhouette_score(y_test_pca, pca_test_preds) if len(set(pca_test_preds)) > 1 else None
        clustering_results["pca_db_index_test"] = davies_bouldin_score(y_test_pca, pca_test_preds) if len(set(pca_test_preds)) > 1 else None
        clustering_results["pca_acc_test"] = clustering_accuracy(pca_test_preds, test_labels)
        clustering_results["pca_gini_test"] = compute_gini(test_labels, pca_test_preds)
    else:
        clustering_results["pca_silhouette_train"] = clustering_results.get("silhouette_train")
        clustering_results["pca_db_index_train"] = clustering_results.get("db_index_train")
        clustering_results["pca_acc_train"] = clustering_results.get("acc_train")
        clustering_results["pca_gini_train"] = clustering_results.get("gini_train")
        clustering_results["pca_silhouette_test"] = clustering_results.get("silhouette_test")
        clustering_results["pca_db_index_test"] = clustering_results.get("db_index_test")
        clustering_results["pca_acc_test"] = clustering_results.get("acc_test")
        clustering_results["pca_gini_test"] = clustering_results.get("gini_test")
        pca_train_preds = train_preds
        pca_test_preds = test_preds

    # UMAP-based dimension reduction and clustering
    if y_train.shape[1] > 1:
        umap_model = umap.UMAP(n_components=n_components, random_state=42)
        y_train_umap = umap_model.fit_transform(y_train)
        y_test_umap = umap_model.transform(y_test)

        kmeans_umap = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        umap_train_preds = kmeans_umap.fit_predict(y_train_umap)
        umap_test_preds = kmeans_umap.predict(y_test_umap)

        clustering_results['n_k_umap_train'] = len(np.unique(umap_train_preds))
        clustering_results["umap_silhouette_train"] = silhouette_score(y_train_umap, umap_train_preds) if len(set(umap_train_preds)) > 1 else None
        clustering_results["umap_db_index_train"] = davies_bouldin_score(y_train_umap, umap_train_preds) if len(set(umap_train_preds)) > 1 else None
        clustering_results["umap_acc_train"] = clustering_accuracy(umap_train_preds, train_labels)
        clustering_results["umap_gini_train"] = compute_gini(train_labels, umap_train_preds)

        clustering_results['n_k_umap_test'] = len(np.unique(umap_test_preds))
        clustering_results["umap_silhouette_test"] = silhouette_score(y_test_umap, umap_test_preds) if len(set(umap_test_preds)) > 1 else None
        clustering_results["umap_db_index_test"] = davies_bouldin_score(y_test_umap, umap_test_preds) if len(set(umap_test_preds)) > 1 else None
        clustering_results["umap_acc_test"] = clustering_accuracy(umap_test_preds, test_labels)
        clustering_results["umap_gini_test"] = compute_gini(test_labels, umap_test_preds)
    else:
        clustering_results["umap_silhouette_train"] = clustering_results.get("silhouette_train")
        clustering_results["umap_db_index_train"] = clustering_results.get("db_index_train")
        clustering_results["umap_acc_train"] = clustering_results.get("acc_train")
        clustering_results["umap_gini_train"] = clustering_results.get("gini_train")
        clustering_results["umap_silhouette_test"] = clustering_results.get("silhouette_test")
        clustering_results["umap_db_index_test"] = clustering_results.get("db_index_test")
        clustering_results["umap_acc_test"] = clustering_results.get("acc_test")
        clustering_results["umap_gini_test"] = clustering_results.get("gini_test")
        umap_train_preds = train_preds
        umap_test_preds = test_preds

    # Classification evaluation
    classification_results = {}

    rf = RandomForestClassifier(random_state=42)
    rf.fit(y_train, train_labels)
    rf_train_preds = rf.predict(y_train)
    rf_test_preds = rf.predict(y_test)
    classification_results['rf_acc_train'] = accuracy_score(train_labels, rf_train_preds)
    classification_results['rf_prec_train'] = precision_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_rec_train'] = recall_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_f1_train'] = f1_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_acc_test'] = accuracy_score(test_labels, rf_test_preds)
    classification_results['rf_prec_test'] = precision_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_rec_test'] = recall_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_f1_test'] = f1_score(test_labels, rf_test_preds, average='macro')

    svm = SVC(random_state=42)
    svm.fit(y_train, train_labels)
    svm_train_preds = svm.predict(y_train)
    svm_test_preds = svm.predict(y_test)
    classification_results['svm_acc_train'] = accuracy_score(train_labels, svm_train_preds)
    classification_results['svm_prec_train'] = precision_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_rec_train'] = recall_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_f1_train'] = f1_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_acc_test'] = accuracy_score(test_labels, svm_test_preds)
    classification_results['svm_prec_test'] = precision_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_rec_test'] = recall_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_f1_test'] = f1_score(test_labels, svm_test_preds, average='macro')

    if y_train.shape[1] > 1:
        rf_pca = RandomForestClassifier(random_state=42)
        rf_pca.fit(y_train_pca, train_labels)
        rf_pca_train_preds = rf_pca.predict(y_train_pca)
        rf_pca_test_preds = rf_pca.predict(y_test_pca)
        classification_results['rf_pca_acc_train'] = accuracy_score(train_labels, rf_pca_train_preds)
        classification_results['rf_pca_prec_train'] = precision_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_rec_train'] = recall_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_f1_train'] = f1_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_acc_test'] = accuracy_score(test_labels, rf_pca_test_preds)
        classification_results['rf_pca_prec_test'] = precision_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_rec_test'] = recall_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_f1_test'] = f1_score(test_labels, rf_pca_test_preds, average='macro')

        svm_pca = SVC(random_state=42)
        svm_pca.fit(y_train_pca, train_labels)
        svm_pca_train_preds = svm_pca.predict(y_train_pca)
        svm_pca_test_preds = svm_pca.predict(y_test_pca)
        classification_results['svm_pca_acc_train'] = accuracy_score(train_labels, svm_pca_train_preds)
        classification_results['svm_pca_prec_train'] = precision_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_rec_train'] = recall_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_f1_train'] = f1_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_acc_test'] = accuracy_score(test_labels, svm_pca_test_preds)
        classification_results['svm_pca_prec_test'] = precision_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_rec_test'] = recall_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_f1_test'] = f1_score(test_labels, svm_pca_test_preds, average='macro')
    else:
        for model in ['rf', 'svm']:
            for metric in ['acc', 'prec', 'rec', 'f1']:
                for split in ['train', 'test']:
                    classification_results[f'{model}_pca_{metric}_{split}'] = classification_results[f'{model}_{metric}_{split}']

    # Visualization: 3D scatter plots using PCA and UMAP with Plotly
    if test_preds is not None:
        if y_test.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_test_3d_pca = pca_viz.fit_transform(y_test)
            umap_3d = umap.UMAP(n_components=3, random_state=42)
            y_test_3d_umap = umap_3d.fit_transform(y_test)
        else:
            y_test_3d_pca = y_test
            y_test_3d_umap = y_test

        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter3d(
            x=y_test_3d_pca[:, 0],
            y=y_test_3d_pca[:, 1],
            z=y_test_3d_pca[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in test_preds],
                symbol=[global_marker_dict[t] for t in test_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(test_preds):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(test_labels):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_pca.update_layout(
            title=f'Test Set Clusters (PCA, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_test.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_test.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_test.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600
        )
        fig_pca.write_html(os.path.join(save_folder, 'test_clusters_pca_3d.html'))

        fig_umap = go.Figure()
        fig_umap.add_trace(go.Scatter3d(
            x=y_test_3d_umap[:, 0],
            y=y_test_3d_umap[:, 1],
            z=y_test_3d_umap[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in test_preds],
                symbol=[global_marker_dict[t] for t in test_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(test_preds):
            fig_umap.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(test_labels):
            fig_umap.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_umap.update_layout(
            title=f'Test Set Clusters (UMAP, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_test.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_test.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_test.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600
        )
        fig_umap.write_html(os.path.join(save_folder, 'test_clusters_umap_3d.html'))

    if train_preds is not None:
        if y_train.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_train_3d_pca = pca_viz.fit_transform(y_train)
            umap_3d = umap.UMAP(n_components=3, random_state=42)
            y_train_3d_umap = umap_3d.fit_transform(y_train)
        else:
            y_train_3d_pca = y_train
            y_train_3d_umap = y_train

        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter3d(
            x=y_train_3d_pca[:, 0],
            y=y_train_3d_pca[:, 1],
            z=y_train_3d_pca[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in train_preds],
                symbol=[global_marker_dict[t] for t in train_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(train_preds):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(train_labels):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_pca.update_layout(
            title=f'Train Set Clusters (PCA, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_train.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_train.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_train.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_pca.write_html(os.path.join(save_folder, 'train_clusters_pca_3d.html'))

        fig_umap = go.Figure()
        fig_umap.add_trace(go.Scatter3d(
            x=y_train_3d_umap[:, 0],
            y=y_train_3d_umap[:, 1],
            z=y_train_3d_umap[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in train_preds],
                symbol=[global_marker_dict[t] for t in train_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(train_preds):
            fig_umap.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(train_labels):
            fig_umap.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_umap.update_layout(
            title=f'Train Set Clusters (UMAP, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_train.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_train.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_train.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_umap.write_html(os.path.join(save_folder, 'train_clusters_umap_3d.html'))

    if train_preds is not None:
        Title = f'{method_name}_Train_Clusters_GPS_3D.html'
        fig_gps_train = go.Figure()
        fig_gps_train.add_trace(go.Scatter3d(
            x=GPS_tr[:, 0],
            y=GPS_tr[:, 1],
            z=GPS_tr[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in train_preds],
                symbol=[global_marker_dict[t] for t in train_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(train_preds):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(train_labels):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_gps_train.update_layout(
            title=f'{method_name} Train Clusters (GPS, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title=comp_cols[0],
                yaxis_title=comp_cols[1],
                zaxis_title=comp_cols[2]
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_gps_train.write_html(os.path.join(save_folder, Title))

    if test_preds is not None:
        Title = f'{method_name}_Test_Clusters_GPS_3D.html'
        fig_gps_test = go.Figure()
        fig_gps_test.add_trace(go.Scatter3d(
            x=GPS_ts[:, 0],
            y=GPS_ts[:, 1],
            z=GPS_ts[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in test_preds],
                symbol=[global_marker_dict[t] for t in test_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(test_preds):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(test_labels):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_gps_test.update_layout(
            title=f'{method_name} Test Clusters (GPS, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title=comp_cols[0],
                yaxis_title=comp_cols[1],
                zaxis_title=comp_cols[2]
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_gps_test.write_html(os.path.join(save_folder, Title))

    # Save clustering results to Excel (Sheet1 only)
    clustering_file = os.path.join(results_dir, 'clustering_results.xlsx')
    if os.path.exists(clustering_file):
        with pd.ExcelFile(clustering_file) as xls:
            df_cluster = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_cluster['method'] == method_name) | df_cluster['method'].str.startswith(method_name + ' run')
        run_count = len(df_cluster[matching]) + 1
    else:
        df_cluster = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_cluster = pd.DataFrame([{'method': final_method, **clustering_results}])
    if df_cluster.empty:
        df_cluster = new_row_cluster
    else:
        df_cluster = pd.concat([df_cluster, new_row_cluster], ignore_index=True)
    
    with pd.ExcelWriter(clustering_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        df_cluster.to_excel(writer, sheet_name='Sheet1', index=False)

    # Save classification results to Excel (Sheet1 only)
    classification_file = os.path.join(results_dir, 'classification_results.xlsx')
    if os.path.exists(classification_file):
        with pd.ExcelFile(classification_file) as xls:
            df_classif = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_classif['method'] == method_name) | df_classif['method'].str.startswith(method_name + ' run')
        run_count = len(df_classif[matching]) + 1
    else:
        df_classif = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_classif = pd.DataFrame([{'method': final_method, **classification_results}])
    if df_classif.empty:
        df_classif = new_row_classif
    else:
        df_classif = pd.concat([df_classif, new_row_classif], ignore_index=True)
    
    with pd.ExcelWriter(classification_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        df_classif.to_excel(writer, sheet_name='Sheet1', index=False)

    return clustering_results, pca_train_preds, pca_test_preds, umap_train_preds, umap_test_preds


import plotly.graph_objects as go
import plotly.io as pio
from sklearn.decomposition import PCA
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.cluster import KMeans
import os
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import re
from scipy.stats import chi2_contingency
from scipy.stats import spearmanr

def cramers_v(true_labels, cluster_preds):
    """Compute Cramér’s V association between true labels and cluster assignments."""
    contingency = pd.crosstab(true_labels, cluster_preds)
    chi2 = chi2_contingency(contingency)[0]
    n = contingency.sum().sum()
    r, k = contingency.shape
    return np.sqrt((chi2 / n) / (min(k - 1, r - 1)))

def compute_monotonic_trends(comp_file, cluster_preds, cluster_col='Cluster'):
    """Compute Spearman monotonic trends for each feature across clusters."""
    comp = comp_file.copy()
    comp[cluster_col] = cluster_preds
    trend_scores = {}
    # For each feature column, compute Spearman correlation between cluster order and feature mean
    for col in comp_file.columns:
        if col in ['Label', 'Participant', 'par']:  # skip ID columns
            continue
        means = comp.groupby(cluster_col)[col].mean()
        corr, _ = spearmanr(means.index, means.values)
        trend_scores[col] = corr
    return trend_scores

def clustering_accuracy(preds, labels):
    D = max(preds.max(), labels.max()) + 1
    cost_matrix = np.zeros((D, D), dtype=int)
    for i in range(len(preds)):
        cost_matrix[preds[i], labels[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    return cost_matrix[row_ind, col_ind].sum() / len(preds)

def compute_gini(true_labels, cluster_preds):
    unique_preds = np.unique(cluster_preds)
    gini_sum = 0.0
    total = len(cluster_preds)
    for p in unique_preds:
        mask = cluster_preds == p
        cluster_size = np.sum(mask)
        if cluster_size == 0:
            continue
        class_counts = np.bincount(true_labels[mask])
        probs = class_counts / cluster_size
        gini = 1 - np.sum(probs ** 2)
        gini_sum += gini * cluster_size
    return gini_sum / total if total > 0 else None


def evaluate_clustering(method_name, save_folder, outputs1, outputs2, comp_file, comp_cols, results_dir, name_mapping, n_clusters=3):
    os.makedirs(save_folder, exist_ok=True)
    label_dict = {0: 'Basline', 1: 'Test1', 2: 'Test2'}
    clustering_results = {}
    y_train, train_preds, train_indices, y_test, test_preds, test_indices = outputs1
    labels, persons = outputs2
    train_labels, test_labels = labels[train_indices], labels[test_indices]
    train_persons, test_persons = persons[train_indices], persons[test_indices]

    temp_df = pd.DataFrame({'par': persons, 'Label': labels})
    # 🎯 FIX: Normalize dashes to underscores in temp_df
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)
    # Merge with df to get GPS_equal for matching Par and Label pairs
    if 'Participant' in comp_file.columns:
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: next((value for key, value in name_mapping.items() 
                            if re.search(re.escape(key), str(x), re.IGNORECASE)), None)
        )

    # FIX: Convert dtypes to match temp_df
    comp_file['Label'] = comp_file['Label'].astype('int32')
    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)  # Match temp_df's par dtype

    merged = temp_df.merge(comp_file, on=['par', 'Label'], how='left')

    # Extract GPS_equal as a 2D array (n_samples, 3)
    GPS_equal = merged[comp_cols].values
    GPS_tr = np.array(GPS_equal[train_indices])
    GPS_ts = np.array(GPS_equal[test_indices])
    
    # Common color and marker dictionaries
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    markers = ['circle', 'square', 'x', 'diamond', 'triangle-down', 'triangle-left', 'triangle-right', 'pentagon', 'star', 'hexagon']
    
    # Create global mapping for consistent colors/markers across all plots
    global_color_dict = {i: colors[i % len(colors)] for i in range(n_clusters)}
    global_marker_dict = {i: markers[i % len(markers)] for i in range(3)}
    
    # Original clustering evaluation
    if train_preds is not None:
        clustering_results['n_k_train'] = len(np.unique(train_preds))
        clustering_results["silhouette_train"] = silhouette_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        clustering_results["db_index_train"] = davies_bouldin_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        clustering_results["acc_train"] = clustering_accuracy(train_preds, train_labels)
        clustering_results["gini_train"] = compute_gini(train_labels, train_preds)
        clustering_results["cramers_v_train"] = cramers_v(train_labels, train_preds)

    if test_preds is not None:
        clustering_results['n_k_test'] = len(np.unique(test_preds))
        clustering_results["silhouette_test"] = silhouette_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        clustering_results["db_index_test"] = davies_bouldin_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        clustering_results["acc_test"] = clustering_accuracy(test_preds, test_labels)
        clustering_results["gini_test"] = compute_gini(test_labels, test_preds)
        clustering_results["cramers_v_test"] = cramers_v(test_labels, test_preds)

    # PCA-based dimension reduction and clustering
    if y_train.shape[1] > 1:
        n_components = min(10, y_train.shape[1] - 1)
        pca = PCA(n_components=n_components, random_state=42)
        y_train_pca = pca.fit_transform(y_train)
        y_test_pca = pca.transform(y_test)

        kmeans_pca = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        pca_train_preds = kmeans_pca.fit_predict(y_train_pca)
        pca_test_preds = kmeans_pca.predict(y_test_pca)

        clustering_results['n_k_pca_train'] = len(np.unique(pca_train_preds))
        clustering_results["pca_silhouette_train"] = silhouette_score(y_train_pca, pca_train_preds) if len(set(pca_train_preds)) > 1 else None
        clustering_results["pca_db_index_train"] = davies_bouldin_score(y_train_pca, pca_train_preds) if len(set(pca_train_preds)) > 1 else None
        clustering_results["pca_acc_train"] = clustering_accuracy(pca_train_preds, train_labels)
        clustering_results["pca_gini_train"] = compute_gini(train_labels, pca_train_preds)
        clustering_results["pca_cramers_v_train"] = cramers_v(train_labels, pca_train_preds)

        clustering_results['n_k_pca_test'] = len(np.unique(pca_test_preds))
        clustering_results["pca_silhouette_test"] = silhouette_score(y_test_pca, pca_test_preds) if len(set(pca_test_preds)) > 1 else None
        clustering_results["pca_db_index_test"] = davies_bouldin_score(y_test_pca, pca_test_preds) if len(set(pca_test_preds)) > 1 else None
        clustering_results["pca_acc_test"] = clustering_accuracy(pca_test_preds, test_labels)
        clustering_results["pca_gini_test"] = compute_gini(test_labels, pca_test_preds)
        clustering_results["pca_cramers_v_test"] = cramers_v(test_labels, pca_test_preds)
    else:
        clustering_results["pca_silhouette_train"] = clustering_results.get("silhouette_train")
        clustering_results["pca_db_index_train"] = clustering_results.get("db_index_train")
        clustering_results["pca_acc_train"] = clustering_results.get("acc_train")
        clustering_results["pca_gini_train"] = clustering_results.get("gini_train")
        clustering_results["pca_cramers_v_train"] = clustering_results.get("cramers_v_train")
        clustering_results["pca_silhouette_test"] = clustering_results.get("silhouette_test")
        clustering_results["pca_db_index_test"] = clustering_results.get("db_index_test")
        clustering_results["pca_acc_test"] = clustering_results.get("acc_test")
        clustering_results["pca_gini_test"] = clustering_results.get("gini_test")
        clustering_results["pca_cramers_v_test"] = clustering_results.get("cramers_v_test")
        pca_train_preds = train_preds
        pca_test_preds = test_preds

    # Classification evaluation
    classification_results = {}

    rf = RandomForestClassifier(random_state=42)
    rf.fit(y_train, train_labels)
    rf_train_preds = rf.predict(y_train)
    rf_test_preds = rf.predict(y_test)
    classification_results['rf_acc_train'] = accuracy_score(train_labels, rf_train_preds)
    classification_results['rf_prec_train'] = precision_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_rec_train'] = recall_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_f1_train'] = f1_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_acc_test'] = accuracy_score(test_labels, rf_test_preds)
    classification_results['rf_prec_test'] = precision_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_rec_test'] = recall_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_f1_test'] = f1_score(test_labels, rf_test_preds, average='macro')

    svm = SVC(random_state=42)
    svm.fit(y_train, train_labels)
    svm_train_preds = svm.predict(y_train)
    svm_test_preds = svm.predict(y_test)
    classification_results['svm_acc_train'] = accuracy_score(train_labels, svm_train_preds)
    classification_results['svm_prec_train'] = precision_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_rec_train'] = recall_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_f1_train'] = f1_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_acc_test'] = accuracy_score(test_labels, svm_test_preds)
    classification_results['svm_prec_test'] = precision_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_rec_test'] = recall_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_f1_test'] = f1_score(test_labels, svm_test_preds, average='macro')

    if y_train.shape[1] > 1:
        rf_pca = RandomForestClassifier(random_state=42)
        rf_pca.fit(y_train_pca, train_labels)
        rf_pca_train_preds = rf_pca.predict(y_train_pca)
        rf_pca_test_preds = rf_pca.predict(y_test_pca)
        classification_results['rf_pca_acc_train'] = accuracy_score(train_labels, rf_pca_train_preds)
        classification_results['rf_pca_prec_train'] = precision_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_rec_train'] = recall_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_f1_train'] = f1_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_acc_test'] = accuracy_score(test_labels, rf_pca_test_preds)
        classification_results['rf_pca_prec_test'] = precision_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_rec_test'] = recall_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_f1_test'] = f1_score(test_labels, rf_pca_test_preds, average='macro')

        svm_pca = SVC(random_state=42)
        svm_pca.fit(y_train_pca, train_labels)
        svm_pca_train_preds = svm_pca.predict(y_train_pca)
        svm_pca_test_preds = svm_pca.predict(y_test_pca)
        classification_results['svm_pca_acc_train'] = accuracy_score(train_labels, svm_pca_train_preds)
        classification_results['svm_pca_prec_train'] = precision_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_rec_train'] = recall_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_f1_train'] = f1_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_acc_test'] = accuracy_score(test_labels, svm_pca_test_preds)
        classification_results['svm_pca_prec_test'] = precision_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_rec_test'] = recall_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_f1_test'] = f1_score(test_labels, svm_pca_test_preds, average='macro')
    else:
        for model in ['rf', 'svm']:
            for metric in ['acc', 'prec', 'rec', 'f1']:
                for split in ['train', 'test']:
                    classification_results[f'{model}_pca_{metric}_{split}'] = classification_results[f'{model}_{metric}_{split}']

    # Visualization: 3D scatter plots using PCA with Plotly
    if test_preds is not None:
        if y_test.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_test_3d_pca = pca_viz.fit_transform(y_test)
        else:
            y_test_3d_pca = y_test

        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter3d(
            x=y_test_3d_pca[:, 0],
            y=y_test_3d_pca[:, 1],
            z=y_test_3d_pca[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in test_preds],
                symbol=[global_marker_dict[t] for t in test_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(test_preds):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(test_labels):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_pca.update_layout(
            title=f'Test Set Clusters (PCA, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_test.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_test.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_test.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600
        )
        fig_pca.write_html(os.path.join(save_folder, 'test_clusters_pca_3d.html'))


    if train_preds is not None:
        if y_train.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_train_3d_pca = pca_viz.fit_transform(y_train)
        else:
            y_train_3d_pca = y_train

        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter3d(
            x=y_train_3d_pca[:, 0],
            y=y_train_3d_pca[:, 1],
            z=y_train_3d_pca[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in train_preds],
                symbol=[global_marker_dict[t] for t in train_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(train_preds):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(train_labels):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_pca.update_layout(
            title=f'Train Set Clusters (PCA, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_train.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_train.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_train.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_pca.write_html(os.path.join(save_folder, 'train_clusters_pca_3d.html'))


    if train_preds is not None:
        Title = f'{method_name}_Train_Clusters_GPS_3D.html'
        fig_gps_train = go.Figure()
        fig_gps_train.add_trace(go.Scatter3d(
            x=GPS_tr[:, 0],
            y=GPS_tr[:, 1],
            z=GPS_tr[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in train_preds],
                symbol=[global_marker_dict[t] for t in train_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(train_preds):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(train_labels):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_gps_train.update_layout(
            title=f'{method_name} Train Clusters (GPS, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title=comp_cols[0],
                yaxis_title=comp_cols[1],
                zaxis_title=comp_cols[2]
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_gps_train.write_html(os.path.join(save_folder, Title))

    if test_preds is not None:
        Title = f'{method_name}_Test_Clusters_GPS_3D.html'
        fig_gps_test = go.Figure()
        fig_gps_test.add_trace(go.Scatter3d(
            x=GPS_ts[:, 0],
            y=GPS_ts[:, 1],
            z=GPS_ts[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in test_preds],
                symbol=[global_marker_dict[t] for t in test_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(test_preds):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(test_labels):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_gps_test.update_layout(
            title=f'{method_name} Test Clusters (GPS, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title=comp_cols[0],
                yaxis_title=comp_cols[1],
                zaxis_title=comp_cols[2]
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_gps_test.write_html(os.path.join(save_folder, Title))

    # Monotonic trends calculation
    all_preds = np.zeros(len(labels), dtype=int)
    if train_preds is not None:
        all_preds[train_indices] = train_preds
    if test_preds is not None:
        all_preds[test_indices] = test_preds
    all_labels = labels

    # Compute remapping using Hungarian algorithm on all data
    D = max(all_preds.max(), all_labels.max()) + 1
    cost_matrix = np.zeros((D, D), dtype=int)
    for i in range(len(all_preds)):
        cost_matrix[all_preds[i], all_labels[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    remap_dict = dict(zip(row_ind, col_ind))
    remapped_preds = np.array([remap_dict.get(p, p) for p in all_preds])  # Default to original if not in map

    # Compute trends
    trend_scores = compute_monotonic_trends(merged, remapped_preds)
    sorted_features = sorted(trend_scores, key=lambda x: abs(trend_scores[x]), reverse=True)[:3]

    # Prepare monotonic results
    monotonic_results = {}
    comp = merged.copy()
    comp['Cluster'] = remapped_preds
    for idx, feature in enumerate(sorted_features, 1):
        monotonic_results[f'feature{idx}'] = feature
        monotonic_results[f'corr{idx}'] = trend_scores[feature]
        means = comp.groupby('Cluster')[feature].mean()
        for cluster in range(n_clusters):
            monotonic_results[f'mean{idx}_{cluster}'] = means.get(cluster, np.nan)

    # Save clustering results to Excel (Sheet1 only)
    clustering_file = os.path.join(results_dir, 'clustering_results.xlsx')
    if os.path.exists(clustering_file):
        with pd.ExcelFile(clustering_file) as xls:
            df_cluster = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_cluster['method'] == method_name) | df_cluster['method'].str.startswith(method_name + ' run')
        run_count = len(df_cluster[matching]) + 1
    else:
        df_cluster = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_cluster = pd.DataFrame([{'method': final_method, **clustering_results}])
    if df_cluster.empty:
        df_cluster = new_row_cluster
    else:
        df_cluster = pd.concat([df_cluster, new_row_cluster], ignore_index=True)
    
    with pd.ExcelWriter(clustering_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        df_cluster.to_excel(writer, sheet_name='Sheet1', index=False)

    # Save classification results to Excel (Sheet1 only)
    classification_file = os.path.join(results_dir, 'classification_results.xlsx')
    if os.path.exists(classification_file):
        with pd.ExcelFile(classification_file) as xls:
            df_classif = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_classif['method'] == method_name) | df_classif['method'].str.startswith(method_name + ' run')
        run_count = len(df_classif[matching]) + 1
    else:
        df_classif = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_classif = pd.DataFrame([{'method': final_method, **classification_results}])
    if df_classif.empty:
        df_classif = new_row_classif
    else:
        df_classif = pd.concat([df_classif, new_row_classif], ignore_index=True)
    
    with pd.ExcelWriter(classification_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        df_classif.to_excel(writer, sheet_name='Sheet1', index=False)

    # Save monotonic results to Excel (Sheet1 only)
    monotonic_file = os.path.join(results_dir, 'monotonic_results.xlsx')
    if os.path.exists(monotonic_file):
        with pd.ExcelFile(monotonic_file) as xls:
            df_monotonic = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_monotonic['method'] == method_name) | df_monotonic['method'].str.startswith(method_name + ' run')
        run_count = len(df_monotonic[matching]) + 1
    else:
        df_monotonic = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_monotonic = pd.DataFrame([{'method': final_method, **monotonic_results}])
    if df_monotonic.empty:
        df_monotonic = new_row_monotonic
    else:
        df_monotonic = pd.concat([df_monotonic, new_row_monotonic], ignore_index=True)
    
    with pd.ExcelWriter(monotonic_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        df_monotonic.to_excel(writer, sheet_name='Sheet1', index=False)

    return clustering_results, pca_train_preds, pca_test_preds


import plotly.graph_objects as go
import plotly.io as pio
from sklearn.decomposition import PCA
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.cluster import KMeans
import os
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import re
from scipy.stats import chi2_contingency
from scipy.stats import spearmanr

def cramers_v(true_labels, cluster_preds):
    """Compute Cramér’s V association between true labels and cluster assignments."""
    contingency = pd.crosstab(true_labels, cluster_preds)
    chi2 = chi2_contingency(contingency)[0]
    n = contingency.sum().sum()
    r, k = contingency.shape
    return np.sqrt((chi2 / n) / (min(k - 1, r - 1)))

def compute_monotonic_trends(comp_file, cluster_preds, cluster_col='Cluster'):
    """Compute Spearman monotonic trends for each feature across clusters."""
    comp = comp_file.copy()
    comp[cluster_col] = cluster_preds
    trend_scores = {}
    # For each feature column, compute Spearman correlation between cluster order and feature mean
    for col in comp_file.columns:
        if col in ['Label', 'Participant', 'par']:  # skip ID columns
            continue
        means = comp.groupby(cluster_col)[col].mean()
        corr, _ = spearmanr(means.index, means.values)
        trend_scores[col] = corr
    return trend_scores

def clustering_accuracy(preds, labels):
    D = max(preds.max(), labels.max()) + 1
    cost_matrix = np.zeros((D, D), dtype=int)
    for i in range(len(preds)):
        cost_matrix[preds[i], labels[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    return cost_matrix[row_ind, col_ind].sum() / len(preds)

def compute_gini(true_labels, cluster_preds):
    unique_preds = np.unique(cluster_preds)
    gini_sum = 0.0
    total = len(cluster_preds)
    for p in unique_preds:
        mask = cluster_preds == p
        cluster_size = np.sum(mask)
        if cluster_size == 0:
            continue
        class_counts = np.bincount(true_labels[mask])
        probs = class_counts / cluster_size
        gini = 1 - np.sum(probs ** 2)
        gini_sum += gini * cluster_size
    return gini_sum / total if total > 0 else None


def evaluate_clustering(method_name, save_folder, outputs1, outputs2, comp_file, comp_cols, results_dir, name_mapping, n_clusters=3):
    os.makedirs(save_folder, exist_ok=True)
    label_dict = {0: 'Basline', 1: 'Test1', 2: 'Test2'}
    clustering_results = {}
    y_train, train_preds, train_indices, y_test, test_preds, test_indices = outputs1
    labels, persons = outputs2
    train_labels, test_labels = labels[train_indices], labels[test_indices]
    train_persons, test_persons = persons[train_indices], persons[test_indices]

    temp_df = pd.DataFrame({'par': persons, 'Label': labels})
    # 🎯 FIX: Normalize dashes to underscores in temp_df
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)
    # Merge with df to get GPS_equal for matching Par and Label pairs
    if 'Participant' in comp_file.columns:
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: next((value for key, value in name_mapping.items() 
                            if re.search(re.escape(key), str(x), re.IGNORECASE)), None)
        )

    # FIX: Convert dtypes to match temp_df
    comp_file['Label'] = comp_file['Label'].astype('int32')
    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)  # Match temp_df's par dtype

    merged = temp_df.merge(comp_file, on=['par', 'Label'], how='left')

    # Extract GPS_equal as a 2D array (n_samples, 3)
    GPS_equal = merged[comp_cols].values
    GPS_tr = np.array(GPS_equal[train_indices])
    GPS_ts = np.array(GPS_equal[test_indices])
    
    # Common color and marker dictionaries
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    markers = ['circle', 'square', 'x', 'diamond', 'triangle-down', 'triangle-left', 'triangle-right', 'pentagon', 'star', 'hexagon']
    
    # Create global mapping for consistent colors/markers across all plots
    global_color_dict = {i: colors[i % len(colors)] for i in range(n_clusters)}
    global_marker_dict = {i: markers[i % len(markers)] for i in range(3)}
    
    # Original clustering evaluation
    if train_preds is not None:
        clustering_results['n_k_train'] = len(np.unique(train_preds))
        clustering_results["silhouette_train"] = silhouette_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        clustering_results["db_index_train"] = davies_bouldin_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        clustering_results["acc_train"] = clustering_accuracy(train_preds, train_labels)
        clustering_results["gini_train"] = compute_gini(train_labels, train_preds)
        clustering_results["cramers_v_train"] = cramers_v(train_labels, train_preds)

    if test_preds is not None:
        clustering_results['n_k_test'] = len(np.unique(test_preds))
        clustering_results["silhouette_test"] = silhouette_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        clustering_results["db_index_test"] = davies_bouldin_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        clustering_results["acc_test"] = clustering_accuracy(test_preds, test_labels)
        clustering_results["gini_test"] = compute_gini(test_labels, test_preds)
        clustering_results["cramers_v_test"] = cramers_v(test_labels, test_preds)

    # PCA-based dimension reduction and clustering
    if y_train.shape[1] > 1:
        n_components = min(10, y_train.shape[1] - 1)
        pca = PCA(n_components=n_components, random_state=42)
        y_train_pca = pca.fit_transform(y_train)
        y_test_pca = pca.transform(y_test)

        kmeans_pca = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        pca_train_preds = kmeans_pca.fit_predict(y_train_pca)
        pca_test_preds = kmeans_pca.predict(y_test_pca)

        clustering_results['n_k_pca_train'] = len(np.unique(pca_train_preds))
        clustering_results["pca_silhouette_train"] = silhouette_score(y_train_pca, pca_train_preds) if len(set(pca_train_preds)) > 1 else None
        clustering_results["pca_db_index_train"] = davies_bouldin_score(y_train_pca, pca_train_preds) if len(set(pca_train_preds)) > 1 else None
        clustering_results["pca_acc_train"] = clustering_accuracy(pca_train_preds, train_labels)
        clustering_results["pca_gini_train"] = compute_gini(train_labels, pca_train_preds)
        clustering_results["pca_cramers_v_train"] = cramers_v(train_labels, pca_train_preds)

        clustering_results['n_k_pca_test'] = len(np.unique(pca_test_preds))
        clustering_results["pca_silhouette_test"] = silhouette_score(y_test_pca, pca_test_preds) if len(set(pca_test_preds)) > 1 else None
        clustering_results["pca_db_index_test"] = davies_bouldin_score(y_test_pca, pca_test_preds) if len(set(pca_test_preds)) > 1 else None
        clustering_results["pca_acc_test"] = clustering_accuracy(pca_test_preds, test_labels)
        clustering_results["pca_gini_test"] = compute_gini(test_labels, pca_test_preds)
        clustering_results["pca_cramers_v_test"] = cramers_v(test_labels, pca_test_preds)
    else:
        clustering_results["pca_silhouette_train"] = clustering_results.get("silhouette_train")
        clustering_results["pca_db_index_train"] = clustering_results.get("db_index_train")
        clustering_results["pca_acc_train"] = clustering_results.get("acc_train")
        clustering_results["pca_gini_train"] = clustering_results.get("gini_train")
        clustering_results["pca_cramers_v_train"] = clustering_results.get("cramers_v_train")
        clustering_results["pca_silhouette_test"] = clustering_results.get("silhouette_test")
        clustering_results["pca_db_index_test"] = clustering_results.get("db_index_test")
        clustering_results["pca_acc_test"] = clustering_results.get("acc_test")
        clustering_results["pca_gini_test"] = clustering_results.get("gini_test")
        clustering_results["pca_cramers_v_test"] = clustering_results.get("cramers_v_test")
        pca_train_preds = train_preds
        pca_test_preds = test_preds

    # Classification evaluation
    classification_results = {}

    rf = RandomForestClassifier(random_state=42)
    rf.fit(y_train, train_labels)
    rf_train_preds = rf.predict(y_train)
    rf_test_preds = rf.predict(y_test)
    classification_results['rf_acc_train'] = accuracy_score(train_labels, rf_train_preds)
    classification_results['rf_prec_train'] = precision_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_rec_train'] = recall_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_f1_train'] = f1_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_acc_test'] = accuracy_score(test_labels, rf_test_preds)
    classification_results['rf_prec_test'] = precision_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_rec_test'] = recall_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_f1_test'] = f1_score(test_labels, rf_test_preds, average='macro')

    svm = SVC(random_state=42)
    svm.fit(y_train, train_labels)
    svm_train_preds = svm.predict(y_train)
    svm_test_preds = svm.predict(y_test)
    classification_results['svm_acc_train'] = accuracy_score(train_labels, svm_train_preds)
    classification_results['svm_prec_train'] = precision_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_rec_train'] = recall_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_f1_train'] = f1_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_acc_test'] = accuracy_score(test_labels, svm_test_preds)
    classification_results['svm_prec_test'] = precision_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_rec_test'] = recall_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_f1_test'] = f1_score(test_labels, svm_test_preds, average='macro')

    if y_train.shape[1] > 1:
        rf_pca = RandomForestClassifier(random_state=42)
        rf_pca.fit(y_train_pca, train_labels)
        rf_pca_train_preds = rf_pca.predict(y_train_pca)
        rf_pca_test_preds = rf_pca.predict(y_test_pca)
        classification_results['rf_pca_acc_train'] = accuracy_score(train_labels, rf_pca_train_preds)
        classification_results['rf_pca_prec_train'] = precision_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_rec_train'] = recall_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_f1_train'] = f1_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_acc_test'] = accuracy_score(test_labels, rf_pca_test_preds)
        classification_results['rf_pca_prec_test'] = precision_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_rec_test'] = recall_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_f1_test'] = f1_score(test_labels, rf_pca_test_preds, average='macro')

        svm_pca = SVC(random_state=42)
        svm_pca.fit(y_train_pca, train_labels)
        svm_pca_train_preds = svm_pca.predict(y_train_pca)
        svm_pca_test_preds = svm_pca.predict(y_test_pca)
        classification_results['svm_pca_acc_train'] = accuracy_score(train_labels, svm_pca_train_preds)
        classification_results['svm_pca_prec_train'] = precision_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_rec_train'] = recall_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_f1_train'] = f1_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_acc_test'] = accuracy_score(test_labels, svm_pca_test_preds)
        classification_results['svm_pca_prec_test'] = precision_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_rec_test'] = recall_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_f1_test'] = f1_score(test_labels, svm_pca_test_preds, average='macro')
    else:
        for model in ['rf', 'svm']:
            for metric in ['acc', 'prec', 'rec', 'f1']:
                for split in ['train', 'test']:
                    classification_results[f'{model}_pca_{metric}_{split}'] = classification_results[f'{model}_{metric}_{split}']

    # Visualization: 3D scatter plots using PCA with Plotly
    if test_preds is not None:
        if y_test.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_test_3d_pca = pca_viz.fit_transform(y_test)
        else:
            y_test_3d_pca = y_test

        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter3d(
            x=y_test_3d_pca[:, 0],
            y=y_test_3d_pca[:, 1],
            z=y_test_3d_pca[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in test_preds],
                symbol=[global_marker_dict[t] for t in test_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(test_preds):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(test_labels):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_pca.update_layout(
            title=f'Test Set Clusters (PCA, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_test.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_test.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_test.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600
        )
        fig_pca.write_html(os.path.join(save_folder, 'test_clusters_pca_3d.html'))


    if train_preds is not None:
        if y_train.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_train_3d_pca = pca_viz.fit_transform(y_train)
        else:
            y_train_3d_pca = y_train

        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter3d(
            x=y_train_3d_pca[:, 0],
            y=y_train_3d_pca[:, 1],
            z=y_train_3d_pca[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in train_preds],
                symbol=[global_marker_dict[t] for t in train_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(train_preds):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(train_labels):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_pca.update_layout(
            title=f'Train Set Clusters (PCA, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_train.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_train.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_train.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_pca.write_html(os.path.join(save_folder, 'train_clusters_pca_3d.html'))


    if train_preds is not None:
        Title = f'{method_name}_Train_Clusters_GPS_3D.html'
        fig_gps_train = go.Figure()
        fig_gps_train.add_trace(go.Scatter3d(
            x=GPS_tr[:, 0],
            y=GPS_tr[:, 1],
            z=GPS_tr[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in train_preds],
                symbol=[global_marker_dict[t] for t in train_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(train_preds):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(train_labels):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_gps_train.update_layout(
            title=f'{method_name} Train Clusters (GPS, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title=comp_cols[0],
                yaxis_title=comp_cols[1],
                zaxis_title=comp_cols[2]
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_gps_train.write_html(os.path.join(save_folder, Title))

    if test_preds is not None:
        Title = f'{method_name}_Test_Clusters_GPS_3D.html'
        fig_gps_test = go.Figure()
        fig_gps_test.add_trace(go.Scatter3d(
            x=GPS_ts[:, 0],
            y=GPS_ts[:, 1],
            z=GPS_ts[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in test_preds],
                symbol=[global_marker_dict[t] for t in test_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(test_preds):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(test_labels):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_gps_test.update_layout(
            title=f'{method_name} Test Clusters (GPS, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title=comp_cols[0],
                yaxis_title=comp_cols[1],
                zaxis_title=comp_cols[2]
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_gps_test.write_html(os.path.join(save_folder, Title))

    # Monotonic trends calculation
    all_preds = np.zeros(len(labels), dtype=int)
    if train_preds is not None:
        all_preds[train_indices] = train_preds
    if test_preds is not None:
        all_preds[test_indices] = test_preds
    all_labels = labels

    # Compute remapping using Hungarian algorithm on all data
    D = max(all_preds.max(), all_labels.max()) + 1
    cost_matrix = np.zeros((D, D), dtype=int)
    for i in range(len(all_preds)):
        cost_matrix[all_preds[i], all_labels[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    remap_dict = dict(zip(row_ind, col_ind))
    remapped_preds = np.array([remap_dict.get(p, p) for p in all_preds])  # Default to original if not in map

    # Compute trends
    trend_scores = compute_monotonic_trends(merged, remapped_preds)
    sorted_features = sorted(trend_scores, key=lambda x: abs(trend_scores[x]), reverse=True)[:3]

    # Prepare monotonic results
    monotonic_results = {}
    comp = merged.copy()
    comp['Cluster'] = remapped_preds
    for idx, feature in enumerate(sorted_features, 1):
        monotonic_results[f'feature{idx}'] = feature
        monotonic_results[f'corr{idx}'] = trend_scores[feature]
        means = comp.groupby('Cluster')[feature].mean()
        for cluster in range(n_clusters):
            monotonic_results[f'mean{idx}_{cluster}'] = means.get(cluster, np.nan)

    # Save clustering results to Excel (Sheet1 only)
    clustering_file = os.path.join(results_dir, 'clustering_results.xlsx')
    exists = os.path.exists(clustering_file)
    if exists:
        with pd.ExcelFile(clustering_file) as xls:
            df_cluster = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_cluster['method'] == method_name) | df_cluster['method'].str.startswith(method_name + ' run')
        run_count = len(df_cluster[matching]) + 1
    else:
        df_cluster = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_cluster = pd.DataFrame([{'method': final_method, **clustering_results}])
    if df_cluster.empty:
        df_cluster = new_row_cluster
    else:
        df_cluster = pd.concat([df_cluster, new_row_cluster], ignore_index=True)
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a':
        writer_kwargs['if_sheet_exists'] = 'replace'
    with pd.ExcelWriter(clustering_file, **writer_kwargs) as writer:
        df_cluster.to_excel(writer, sheet_name='Sheet1', index=False)

    # Save classification results to Excel (Sheet1 only)
    classification_file = os.path.join(results_dir, 'classification_results.xlsx')
    exists = os.path.exists(classification_file)
    if exists:
        with pd.ExcelFile(classification_file) as xls:
            df_classif = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_classif['method'] == method_name) | df_classif['method'].str.startswith(method_name + ' run')
        run_count = len(df_classif[matching]) + 1
    else:
        df_classif = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_classif = pd.DataFrame([{'method': final_method, **classification_results}])
    if df_classif.empty:
        df_classif = new_row_classif
    else:
        df_classif = pd.concat([df_classif, new_row_classif], ignore_index=True)
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a':
        writer_kwargs['if_sheet_exists'] = 'replace'
    with pd.ExcelWriter(classification_file, **writer_kwargs) as writer:
        df_classif.to_excel(writer, sheet_name='Sheet1', index=False)

    # Save monotonic results to Excel (Sheet1 only)
    monotonic_file = os.path.join(results_dir, 'monotonic_results.xlsx')
    exists = os.path.exists(monotonic_file)
    if exists:
        with pd.ExcelFile(monotonic_file) as xls:
            df_monotonic = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_monotonic['method'] == method_name) | df_monotonic['method'].str.startswith(method_name + ' run')
        run_count = len(df_monotonic[matching]) + 1
    else:
        df_monotonic = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_monotonic = pd.DataFrame([{'method': final_method, **monotonic_results}])
    if df_monotonic.empty:
        df_monotonic = new_row_monotonic
    else:
        df_monotonic = pd.concat([df_monotonic, new_row_monotonic], ignore_index=True)
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a':
        writer_kwargs['if_sheet_exists'] = 'replace'
    with pd.ExcelWriter(monotonic_file, **writer_kwargs) as writer:
        df_monotonic.to_excel(writer, sheet_name='Sheet1', index=False)

    return clustering_results, pca_train_preds, pca_test_preds


import plotly.graph_objects as go
import plotly.io as pio
from sklearn.decomposition import PCA
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.cluster import KMeans
import os
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import re
from scipy.stats import chi2_contingency
from scipy.stats import spearmanr
import itertools

def cramers_v(true_labels, cluster_preds):
    """Compute Cramér’s V association between true labels and cluster assignments."""
    contingency = pd.crosstab(true_labels, cluster_preds)
    chi2 = chi2_contingency(contingency)[0]
    n = contingency.sum().sum()
    r, k = contingency.shape
    return np.sqrt((chi2 / n) / (min(k - 1, r - 1)))

def compute_monotonic_trends(comp_file, cluster_preds, cluster_col='Cluster'):
    """Compute Spearman monotonic trends for each feature across clusters."""
    comp = comp_file.copy()
    comp[cluster_col] = cluster_preds
    trend_scores = {}
    # For each feature column, compute Spearman correlation between cluster order and feature mean
    for col in comp_file.columns:
        if col in ['Label', 'Participant', 'par']:  # skip ID columns
            continue
        means = comp.groupby(cluster_col)[col].mean()
        corr, _ = spearmanr(means.index, means.values)
        trend_scores[col] = corr
    return trend_scores

def find_optimal_cluster_ordering(comp_file, cluster_preds, n_clusters, cluster_col='Cluster'):
    """Find the permutation of cluster labels that maximizes the sum of absolute Spearman correlations across features."""
    comp = comp_file.copy()
    comp[cluster_col] = cluster_preds
    unique_clusters = sorted(comp[cluster_col].unique())
    if len(unique_clusters) != n_clusters:
        # If not all clusters present, return original
        return {c: c for c in unique_clusters}

    max_sum_abs_corr = -np.inf
    best_perm = None
    features = [col for col in comp_file.columns if col not in ['Label', 'Participant', 'par', cluster_col]]

    for perm in itertools.permutations(range(n_clusters)):
        mapping = dict(zip(unique_clusters, perm))
        remapped = comp[cluster_col].map(mapping)
        comp_temp = comp.copy()
        comp_temp[cluster_col] = remapped

        sum_abs_corr = 0
        for col in features:
            means = comp_temp.groupby(cluster_col)[col].mean().sort_index()
            if len(means) == n_clusters:
                corr, _ = spearmanr(means.index, means.values)
                sum_abs_corr += abs(corr)

        if sum_abs_corr > max_sum_abs_corr:
            max_sum_abs_corr = sum_abs_corr
            best_perm = mapping

    return best_perm


def find_optimal_cluster_ordering(df, cluster_labels, n_clusters):
    """
    Find the optimal ordering of clusters to maximize monotonic trends.
    """
    from scipy.stats import spearmanr
    import numpy as np
    import itertools

    comp = df.copy()
    comp['Cluster'] = cluster_labels

    # Get all numeric features (exclude non-numeric like 'par', 'Label', etc.)
    numeric_cols = comp.select_dtypes(include=[np.number]).columns
    numeric_cols = [c for c in numeric_cols if c not in ['Label', 'Cluster']]  # safety

    if len(numeric_cols) == 0:
        return {i: i for i in range(n_clusters)}  # no features → identity

    # Precompute means for all clusters and all features
    means_df = comp.groupby('Cluster')[numeric_cols].mean()  # shape: (n_clusters, n_features)

    # Try all permutations of cluster ordering
    best_corr = -np.inf
    best_mapping = None

    for perm in itertools.permutations(range(n_clusters)):
        # Remap clusters according to this perm
        mapping = {old: new for old, new in enumerate(perm)}
        remapped = comp['Cluster'].map(mapping)

        # Compute monotonicity across ALL features
        total_corr = 0.0
        for feature in numeric_cols:
            feature_means = means_df.loc[list(perm), feature].values  # ordered by perm
            # Spearman between ordered cluster ids (0,1,2...) and feature means
            corr, _ = spearmanr(np.arange(n_clusters), feature_means)
            total_corr += corr  # sum absolute? or raw? Here we sum raw to reward consistent direction

        if total_corr > best_corr:
            best_corr = total_corr
            best_mapping = mapping

    return best_mapping if best_mapping is not None else {i: i for i in range(n_clusters)}


def compute_monotonic_trends(df, cluster_labels):
    comp = df.copy()
    comp['Cluster'] = cluster_labels
    numeric_cols = comp.select_dtypes(include=[np.number]).columns
    numeric_cols = [c for c in numeric_cols if c not in ['Label', 'Cluster']]

    means_df = comp.groupby('Cluster')[numeric_cols].mean()
    trends = {}
    for feature in numeric_cols:
        # Assume clusters are 0 to n-1; sort by cluster id
        sorted_means = means_df.loc[sorted(means_df.index), feature].values
        corr, _ = spearmanr(np.arange(len(sorted_means)), sorted_means)
        trends[feature] = corr
    return trends


def clustering_accuracy(preds, labels):
    D = max(preds.max(), labels.max()) + 1
    cost_matrix = np.zeros((D, D), dtype=int)
    for i in range(len(preds)):
        cost_matrix[preds[i], labels[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    return cost_matrix[row_ind, col_ind].sum() / len(preds)

def compute_gini(true_labels, cluster_preds):
    unique_preds = np.unique(cluster_preds)
    gini_sum = 0.0
    total = len(cluster_preds)
    for p in unique_preds:
        mask = cluster_preds == p
        cluster_size = np.sum(mask)
        if cluster_size == 0:
            continue
        class_counts = np.bincount(true_labels[mask])
        probs = class_counts / cluster_size
        gini = 1 - np.sum(probs ** 2)
        gini_sum += gini * cluster_size
    return gini_sum / total if total > 0 else None


def evaluate_clustering(method_name, save_folder, outputs1, outputs2, comp_file, comp_cols, results_dir, name_mapping, n_clusters=3):
    os.makedirs(save_folder, exist_ok=True)
    label_dict = {0: 'Basline', 1: 'Test1', 2: 'Test2'}
    clustering_results = {}
    y_train, train_preds, train_indices, y_test, test_preds, test_indices = outputs1
    labels, persons = outputs2
    train_labels, test_labels = labels[train_indices], labels[test_indices]
    train_persons, test_persons = persons[train_indices], persons[test_indices]

    temp_df = pd.DataFrame({'par': persons, 'Label': labels})
    # 🎯 FIX: Normalize dashes to underscores in temp_df
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)
    # Merge with df to get GPS_equal for matching Par and Label pairs
    if 'Participant' in comp_file.columns:
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: next((value for key, value in name_mapping.items() 
                            if re.search(re.escape(key), str(x), re.IGNORECASE)), None)
        )

    # FIX: Convert dtypes to match temp_df
    comp_file['Label'] = comp_file['Label'].astype('int32')
    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)  # Match temp_df's par dtype

    merged = temp_df.merge(comp_file, on=['par', 'Label'], how='left')

    # Extract GPS_equal as a 2D array (n_samples, 3)
    GPS_equal = merged[comp_cols].values
    GPS_tr = np.array(GPS_equal[train_indices])
    GPS_ts = np.array(GPS_equal[test_indices])
    
    # Common color and marker dictionaries
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    markers = ['circle', 'square', 'x', 'diamond', 'triangle-down', 'triangle-left', 'triangle-right', 'pentagon', 'star', 'hexagon']
    
    # Create global mapping for consistent colors/markers across all plots
    global_color_dict = {i: colors[i % len(colors)] for i in range(n_clusters)}
    global_marker_dict = {i: markers[i % len(markers)] for i in range(3)}
    
    # Original clustering evaluation
    if train_preds is not None:
        clustering_results['n_k_train'] = len(np.unique(train_preds))
        clustering_results["silhouette_train"] = silhouette_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        clustering_results["db_index_train"] = davies_bouldin_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        clustering_results["acc_train"] = clustering_accuracy(train_preds, train_labels)
        clustering_results["gini_train"] = compute_gini(train_labels, train_preds)
        clustering_results["cramers_v_train"] = cramers_v(train_labels, train_preds)

    if test_preds is not None:
        clustering_results['n_k_test'] = len(np.unique(test_preds))
        clustering_results["silhouette_test"] = silhouette_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        clustering_results["db_index_test"] = davies_bouldin_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        clustering_results["acc_test"] = clustering_accuracy(test_preds, test_labels)
        clustering_results["gini_test"] = compute_gini(test_labels, test_preds)
        clustering_results["cramers_v_test"] = cramers_v(test_labels, test_preds)

    # PCA-based dimension reduction and clustering
    if y_train.shape[1] > 1:
        n_components = min(10, y_train.shape[1] - 1)
        pca = PCA(n_components=n_components, random_state=42)
        y_train_pca = pca.fit_transform(y_train)
        y_test_pca = pca.transform(y_test)

        kmeans_pca = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        pca_train_preds = kmeans_pca.fit_predict(y_train_pca)
        pca_test_preds = kmeans_pca.predict(y_test_pca)

        clustering_results['n_k_pca_train'] = len(np.unique(pca_train_preds))
        clustering_results["pca_silhouette_train"] = silhouette_score(y_train_pca, pca_train_preds) if len(set(pca_train_preds)) > 1 else None
        clustering_results["pca_db_index_train"] = davies_bouldin_score(y_train_pca, pca_train_preds) if len(set(pca_train_preds)) > 1 else None
        clustering_results["pca_acc_train"] = clustering_accuracy(pca_train_preds, train_labels)
        clustering_results["pca_gini_train"] = compute_gini(train_labels, pca_train_preds)
        clustering_results["pca_cramers_v_train"] = cramers_v(train_labels, pca_train_preds)

        clustering_results['n_k_pca_test'] = len(np.unique(pca_test_preds))
        clustering_results["pca_silhouette_test"] = silhouette_score(y_test_pca, pca_test_preds) if len(set(pca_test_preds)) > 1 else None
        clustering_results["pca_db_index_test"] = davies_bouldin_score(y_test_pca, pca_test_preds) if len(set(pca_test_preds)) > 1 else None
        clustering_results["pca_acc_test"] = clustering_accuracy(pca_test_preds, test_labels)
        clustering_results["pca_gini_test"] = compute_gini(test_labels, pca_test_preds)
        clustering_results["pca_cramers_v_test"] = cramers_v(test_labels, pca_test_preds)
    else:
        clustering_results["pca_silhouette_train"] = clustering_results.get("silhouette_train")
        clustering_results["pca_db_index_train"] = clustering_results.get("db_index_train")
        clustering_results["pca_acc_train"] = clustering_results.get("acc_train")
        clustering_results["pca_gini_train"] = clustering_results.get("gini_train")
        clustering_results["pca_cramers_v_train"] = clustering_results.get("cramers_v_train")
        clustering_results["pca_silhouette_test"] = clustering_results.get("silhouette_test")
        clustering_results["pca_db_index_test"] = clustering_results.get("db_index_test")
        clustering_results["pca_acc_test"] = clustering_results.get("acc_test")
        clustering_results["pca_gini_test"] = clustering_results.get("gini_test")
        clustering_results["pca_cramers_v_test"] = clustering_results.get("cramers_v_test")
        pca_train_preds = train_preds
        pca_test_preds = test_preds

    # Classification evaluation
    classification_results = {}

    rf = RandomForestClassifier(random_state=42)
    rf.fit(y_train, train_labels)
    rf_train_preds = rf.predict(y_train)
    rf_test_preds = rf.predict(y_test)
    classification_results['rf_acc_train'] = accuracy_score(train_labels, rf_train_preds)
    classification_results['rf_prec_train'] = precision_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_rec_train'] = recall_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_f1_train'] = f1_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_acc_test'] = accuracy_score(test_labels, rf_test_preds)
    classification_results['rf_prec_test'] = precision_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_rec_test'] = recall_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_f1_test'] = f1_score(test_labels, rf_test_preds, average='macro')

    svm = SVC(random_state=42)
    svm.fit(y_train, train_labels)
    svm_train_preds = svm.predict(y_train)
    svm_test_preds = svm.predict(y_test)
    classification_results['svm_acc_train'] = accuracy_score(train_labels, svm_train_preds)
    classification_results['svm_prec_train'] = precision_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_rec_train'] = recall_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_f1_train'] = f1_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_acc_test'] = accuracy_score(test_labels, svm_test_preds)
    classification_results['svm_prec_test'] = precision_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_rec_test'] = recall_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_f1_test'] = f1_score(test_labels, svm_test_preds, average='macro')

    if y_train.shape[1] > 1:
        rf_pca = RandomForestClassifier(random_state=42)
        rf_pca.fit(y_train_pca, train_labels)
        rf_pca_train_preds = rf_pca.predict(y_train_pca)
        rf_pca_test_preds = rf_pca.predict(y_test_pca)
        classification_results['rf_pca_acc_train'] = accuracy_score(train_labels, rf_pca_train_preds)
        classification_results['rf_pca_prec_train'] = precision_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_rec_train'] = recall_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_f1_train'] = f1_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_acc_test'] = accuracy_score(test_labels, rf_pca_test_preds)
        classification_results['rf_pca_prec_test'] = precision_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_rec_test'] = recall_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_f1_test'] = f1_score(test_labels, rf_pca_test_preds, average='macro')

        svm_pca = SVC(random_state=42)
        svm_pca.fit(y_train_pca, train_labels)
        svm_pca_train_preds = svm_pca.predict(y_train_pca)
        svm_pca_test_preds = svm_pca.predict(y_test_pca)
        classification_results['svm_pca_acc_train'] = accuracy_score(train_labels, svm_pca_train_preds)
        classification_results['svm_pca_prec_train'] = precision_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_rec_train'] = recall_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_f1_train'] = f1_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_acc_test'] = accuracy_score(test_labels, svm_pca_test_preds)
        classification_results['svm_pca_prec_test'] = precision_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_rec_test'] = recall_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_f1_test'] = f1_score(test_labels, svm_pca_test_preds, average='macro')
    else:
        for model in ['rf', 'svm']:
            for metric in ['acc', 'prec', 'rec', 'f1']:
                for split in ['train', 'test']:
                    classification_results[f'{model}_pca_{metric}_{split}'] = classification_results[f'{model}_{metric}_{split}']

    # Visualization: 3D scatter plots using PCA with Plotly
    if test_preds is not None:
        if y_test.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_test_3d_pca = pca_viz.fit_transform(y_test)
        else:
            y_test_3d_pca = y_test

        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter3d(
            x=y_test_3d_pca[:, 0],
            y=y_test_3d_pca[:, 1],
            z=y_test_3d_pca[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in test_preds],
                symbol=[global_marker_dict[t] for t in test_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(test_preds):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(test_labels):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_pca.update_layout(
            title=f'Test Set Clusters (PCA, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_test.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_test.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_test.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600
        )
        fig_pca.write_html(os.path.join(save_folder, 'test_clusters_pca_3d.html'))


    if train_preds is not None:
        if y_train.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_train_3d_pca = pca_viz.fit_transform(y_train)
        else:
            y_train_3d_pca = y_train

        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter3d(
            x=y_train_3d_pca[:, 0],
            y=y_train_3d_pca[:, 1],
            z=y_train_3d_pca[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in train_preds],
                symbol=[global_marker_dict[t] for t in train_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(train_preds):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(train_labels):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_pca.update_layout(
            title=f'Train Set Clusters (PCA, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_train.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_train.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_train.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_pca.write_html(os.path.join(save_folder, 'train_clusters_pca_3d.html'))


    if train_preds is not None:
        Title = f'{method_name}_Train_Clusters_GPS_3D.html'
        fig_gps_train = go.Figure()
        fig_gps_train.add_trace(go.Scatter3d(
            x=GPS_tr[:, 0],
            y=GPS_tr[:, 1],
            z=GPS_tr[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in train_preds],
                symbol=[global_marker_dict[t] for t in train_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(train_preds):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(train_labels):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_gps_train.update_layout(
            title=f'{method_name} Train Clusters (GPS, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title=comp_cols[0],
                yaxis_title=comp_cols[1],
                zaxis_title=comp_cols[2]
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_gps_train.write_html(os.path.join(save_folder, Title))

    if test_preds is not None:
        Title = f'{method_name}_Test_Clusters_GPS_3D.html'
        fig_gps_test = go.Figure()
        fig_gps_test.add_trace(go.Scatter3d(
            x=GPS_ts[:, 0],
            y=GPS_ts[:, 1],
            z=GPS_ts[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in test_preds],
                symbol=[global_marker_dict[t] for t in test_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(test_preds):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(test_labels):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_gps_test.update_layout(
            title=f'{method_name} Test Clusters (GPS, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title=comp_cols[0],
                yaxis_title=comp_cols[1],
                zaxis_title=comp_cols[2]
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_gps_test.write_html(os.path.join(save_folder, Title))

    # Monotonic trends calculation for original predictions
    all_preds = np.zeros(len(labels), dtype=int)
    if train_preds is not None:
        all_preds[train_indices] = train_preds
    if test_preds is not None:
        all_preds[test_indices] = test_preds

    # Find optimal ordering based on predictions only
    optimal_mapping = find_optimal_cluster_ordering(merged, all_preds, n_clusters)
    remapped_preds = np.array([optimal_mapping.get(p, p) for p in all_preds])

    # Compute trends
    trend_scores = compute_monotonic_trends(merged, remapped_preds)
    sorted_features = sorted(trend_scores, key=lambda x: abs(trend_scores[x]), reverse=True)[:3]

    # Prepare monotonic results
    monotonic_results = {}
    comp = merged.copy()
    comp['Cluster'] = remapped_preds
    for idx, feature in enumerate(sorted_features, 1):
        monotonic_results[f'feature{idx}'] = feature
        monotonic_results[f'corr{idx}'] = trend_scores[feature]
        means = comp.groupby('Cluster')[feature].mean()
        for cluster in range(n_clusters):
            monotonic_results[f'mean{idx}_{cluster}'] = means.get(cluster, np.nan)

    # For PCA predictions
    all_pca_preds = np.zeros(len(labels), dtype=int)
    if pca_train_preds is not None:
        all_pca_preds[train_indices] = pca_train_preds
    if pca_test_preds is not None:
        all_pca_preds[test_indices] = pca_test_preds

    optimal_mapping_pca = find_optimal_cluster_ordering(merged, all_pca_preds, n_clusters)
    remapped_pca_preds = np.array([optimal_mapping_pca.get(p, p) for p in all_pca_preds])

    trend_scores_pca = compute_monotonic_trends(merged, remapped_pca_preds)
    sorted_features_pca = sorted(trend_scores_pca, key=lambda x: abs(trend_scores_pca[x]), reverse=True)[:3]

    for idx, feature in enumerate(sorted_features_pca, 1):
        monotonic_results[f'feature{idx}_pca'] = feature
        monotonic_results[f'corr{idx}_pca'] = trend_scores_pca[feature]
        means = comp.groupby('Cluster')[feature].mean()  # Note: using same comp but with pca clusters
        comp['Cluster'] = remapped_pca_preds  # Update cluster for means
        means = comp.groupby('Cluster')[feature].mean()
        for cluster in range(n_clusters):
            monotonic_results[f'mean{idx}_{cluster}_pca'] = means.get(cluster, np.nan)

    # Save clustering results to Excel (Sheet1 only)
    clustering_file = os.path.join(results_dir, 'clustering_results.xlsx')
    exists = os.path.exists(clustering_file)
    if exists:
        with pd.ExcelFile(clustering_file) as xls:
            df_cluster = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_cluster['method'] == method_name) | df_cluster['method'].str.startswith(method_name + ' run')
        run_count = len(df_cluster[matching]) + 1
    else:
        df_cluster = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_cluster = pd.DataFrame([{'method': final_method, **clustering_results}])
    if df_cluster.empty:
        df_cluster = new_row_cluster
    else:
        df_cluster = pd.concat([df_cluster, new_row_cluster], ignore_index=True)
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a':
        writer_kwargs['if_sheet_exists'] = 'replace'
    with pd.ExcelWriter(clustering_file, **writer_kwargs) as writer:
        df_cluster.to_excel(writer, sheet_name='Sheet1', index=False)

    # Save classification results to Excel (Sheet1 only)
    classification_file = os.path.join(results_dir, 'classification_results.xlsx')
    exists = os.path.exists(classification_file)
    if exists:
        with pd.ExcelFile(classification_file) as xls:
            df_classif = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_classif['method'] == method_name) | df_classif['method'].str.startswith(method_name + ' run')
        run_count = len(df_classif[matching]) + 1
    else:
        df_classif = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_classif = pd.DataFrame([{'method': final_method, **classification_results}])
    if df_classif.empty:
        df_classif = new_row_classif
    else:
        df_classif = pd.concat([df_classif, new_row_classif], ignore_index=True)
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a':
        writer_kwargs['if_sheet_exists'] = 'replace'
    with pd.ExcelWriter(classification_file, **writer_kwargs) as writer:
        df_classif.to_excel(writer, sheet_name='Sheet1', index=False)

    # Save monotonic results to Excel (Sheet1 only)
    monotonic_file = os.path.join(results_dir, 'monotonic_results.xlsx')
    exists = os.path.exists(monotonic_file)
    if exists:
        with pd.ExcelFile(monotonic_file) as xls:
            df_monotonic = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_monotonic['method'] == method_name) | df_monotonic['method'].str.startswith(method_name + ' run')
        run_count = len(df_monotonic[matching]) + 1
    else:
        df_monotonic = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_monotonic = pd.DataFrame([{'method': final_method, **monotonic_results}])
    if df_monotonic.empty:
        df_monotonic = new_row_monotonic
    else:
        df_monotonic = pd.concat([df_monotonic, new_row_monotonic], ignore_index=True)
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a':
        writer_kwargs['if_sheet_exists'] = 'replace'
    with pd.ExcelWriter(monotonic_file, **writer_kwargs) as writer:
        df_monotonic.to_excel(writer, sheet_name='Sheet1', index=False)

    return clustering_results, pca_train_preds, pca_test_preds


def evaluate_clustering(method_name, save_folder, outputs1, outputs2, comp_file, comp_cols, results_dir, name_mapping, n_clusters=3,
                        label_dict = {0: 'Basline', 1: 'Test1', 2: 'Test2'}
                        ):
    
    os.makedirs(save_folder, exist_ok=True)
    clustering_results = {}
    y_train, train_preds, train_indices, y_test, test_preds, test_indices = outputs1
    labels, persons = outputs2
    train_labels, test_labels = labels[train_indices], labels[test_indices]
    train_persons, test_persons = persons[train_indices], persons[test_indices]

    temp_df = pd.DataFrame({'par': persons, 'Label': labels})
    # FIX: Normalize dashes to underscores in temp_df
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)
    # Merge with df to get GPS_equal for matching Par and Label pairs
    if 'Participant' in comp_file.columns:
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: next((value for key, value in name_mapping.items() 
                            if re.search(re.escape(key), str(x), re.IGNORECASE)), None)
        )

    # FIX: Convert dtypes to match temp_df
    comp_file['Label'] = comp_file['Label'].astype('int32')
    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)  # Match temp_df's par dtype

    merged = temp_df.merge(comp_file, on=['par', 'Label'], how='left')

    # Extract GPS_equal as a 2D array (n_samples, 3)
    GPS_equal = merged[comp_cols].values
    GPS_tr = np.array(GPS_equal[train_indices])
    GPS_ts = np.array(GPS_equal[test_indices])
    
    # Common color and marker dictionaries
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    markers = ['circle', 'square', 'x', 'diamond', 'triangle-down', 'triangle-left', 'triangle-right', 'pentagon', 'star', 'hexagon']
    
    # Create global mapping for consistent colors/markers across all plots
    global_color_dict = {i: colors[i % len(colors)] for i in range(n_clusters)}
    global_marker_dict = {i: markers[i % len(markers)] for i in range(3)}
    
    # Original clustering evaluation
    if train_preds is not None:
        clustering_results['n_k_train'] = len(np.unique(train_preds))
        clustering_results["silhouette_train"] = silhouette_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        clustering_results["db_index_train"] = davies_bouldin_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        clustering_results["acc_train"] = clustering_accuracy(train_preds, train_labels)
        clustering_results["gini_train"] = compute_gini(train_labels, train_preds)
        clustering_results["cramers_v_train"] = cramers_v(train_labels, train_preds)

    if test_preds is not None:
        clustering_results['n_k_test'] = len(np.unique(test_preds))
        clustering_results["silhouette_test"] = silhouette_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        clustering_results["db_index_test"] = davies_bouldin_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        clustering_results["acc_test"] = clustering_accuracy(test_preds, test_labels)
        clustering_results["gini_test"] = compute_gini(test_labels, test_preds)
        clustering_results["cramers_v_test"] = cramers_v(test_labels, test_preds)

    # PCA-based dimension reduction and clustering
    if y_train.shape[1] > 1:
        n_components = min(10, y_train.shape[1] - 1)
        pca = PCA(n_components=n_components, random_state=42)
        y_train_pca = pca.fit_transform(y_train)
        y_test_pca = pca.transform(y_test)

        kmeans_pca = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        pca_train_preds = kmeans_pca.fit_predict(y_train_pca)
        pca_test_preds = kmeans_pca.predict(y_test_pca)

        clustering_results['n_k_pca_train'] = len(np.unique(pca_train_preds))
        clustering_results["pca_silhouette_train"] = silhouette_score(y_train_pca, pca_train_preds) if len(set(pca_train_preds)) > 1 else None
        clustering_results["pca_db_index_train"] = davies_bouldin_score(y_train_pca, pca_train_preds) if len(set(pca_train_preds)) > 1 else None
        clustering_results["pca_acc_train"] = clustering_accuracy(pca_train_preds, train_labels)
        clustering_results["pca_gini_train"] = compute_gini(train_labels, pca_train_preds)
        clustering_results["pca_cramers_v_train"] = cramers_v(train_labels, pca_train_preds)

        clustering_results['n_k_pca_test'] = len(np.unique(pca_test_preds))
        clustering_results["pca_silhouette_test"] = silhouette_score(y_test_pca, pca_test_preds) if len(set(pca_test_preds)) > 1 else None
        clustering_results["pca_db_index_test"] = davies_bouldin_score(y_test_pca, pca_test_preds) if len(set(pca_test_preds)) > 1 else None
        clustering_results["pca_acc_test"] = clustering_accuracy(pca_test_preds, test_labels)
        clustering_results["pca_gini_test"] = compute_gini(test_labels, pca_test_preds)
        clustering_results["pca_cramers_v_test"] = cramers_v(test_labels, pca_test_preds)
    else:
        clustering_results["pca_silhouette_train"] = clustering_results.get("silhouette_train")
        clustering_results["pca_db_index_train"] = clustering_results.get("db_index_train")
        clustering_results["pca_acc_train"] = clustering_results.get("acc_train")
        clustering_results["pca_gini_train"] = clustering_results.get("gini_train")
        clustering_results["pca_cramers_v_train"] = clustering_results.get("cramers_v_train")
        clustering_results["pca_silhouette_test"] = clustering_results.get("silhouette_test")
        clustering_results["pca_db_index_test"] = clustering_results.get("db_index_test")
        clustering_results["pca_acc_test"] = clustering_results.get("acc_test")
        clustering_results["pca_gini_test"] = clustering_results.get("gini_test")
        clustering_results["pca_cramers_v_test"] = clustering_results.get("cramers_v_test")
        pca_train_preds = train_preds
        pca_test_preds = test_preds

    # Classification evaluation
    classification_results = {}

    rf = RandomForestClassifier(random_state=42)
    rf.fit(y_train, train_labels)
    rf_train_preds = rf.predict(y_train)
    rf_test_preds = rf.predict(y_test)
    classification_results['rf_acc_train'] = accuracy_score(train_labels, rf_train_preds)
    classification_results['rf_prec_train'] = precision_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_rec_train'] = recall_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_f1_train'] = f1_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_acc_test'] = accuracy_score(test_labels, rf_test_preds)
    classification_results['rf_prec_test'] = precision_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_rec_test'] = recall_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_f1_test'] = f1_score(test_labels, rf_test_preds, average='macro')

    svm = SVC(random_state=42)
    svm.fit(y_train, train_labels)
    svm_train_preds = svm.predict(y_train)
    svm_test_preds = svm.predict(y_test)
    classification_results['svm_acc_train'] = accuracy_score(train_labels, svm_train_preds)
    classification_results['svm_prec_train'] = precision_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_rec_train'] = recall_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_f1_train'] = f1_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_acc_test'] = accuracy_score(test_labels, svm_test_preds)
    classification_results['svm_prec_test'] = precision_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_rec_test'] = recall_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_f1_test'] = f1_score(test_labels, svm_test_preds, average='macro')

    if y_train.shape[1] > 1:
        rf_pca = RandomForestClassifier(random_state=42)
        rf_pca.fit(y_train_pca, train_labels)
        rf_pca_train_preds = rf_pca.predict(y_train_pca)
        rf_pca_test_preds = rf_pca.predict(y_test_pca)
        classification_results['rf_pca_acc_train'] = accuracy_score(train_labels, rf_pca_train_preds)
        classification_results['rf_pca_prec_train'] = precision_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_rec_train'] = recall_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_f1_train'] = f1_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_acc_test'] = accuracy_score(test_labels, rf_pca_test_preds)
        classification_results['rf_pca_prec_test'] = precision_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_rec_test'] = recall_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_f1_test'] = f1_score(test_labels, rf_pca_test_preds, average='macro')

        svm_pca = SVC(random_state=42)
        svm_pca.fit(y_train_pca, train_labels)
        svm_pca_train_preds = svm_pca.predict(y_train_pca)
        svm_pca_test_preds = svm_pca.predict(y_test_pca)
        classification_results['svm_pca_acc_train'] = accuracy_score(train_labels, svm_pca_train_preds)
        classification_results['svm_pca_prec_train'] = precision_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_rec_train'] = recall_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_f1_train'] = f1_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_acc_test'] = accuracy_score(test_labels, svm_pca_test_preds)
        classification_results['svm_pca_prec_test'] = precision_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_rec_test'] = recall_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_f1_test'] = f1_score(test_labels, svm_pca_test_preds, average='macro')
    else:
        for model in ['rf', 'svm']:
            for metric in ['acc', 'prec', 'rec', 'f1']:
                for split in ['train', 'test']:
                    classification_results[f'{model}_pca_{metric}_{split}'] = classification_results[f'{model}_{metric}_{split}']

    # Visualization: 3D scatter plots using PCA with Plotly
    if test_preds is not None:
        if y_test.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_test_3d_pca = pca_viz.fit_transform(y_test)
        else:
            y_test_3d_pca = y_test

        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter3d(
            x=y_test_3d_pca[:, 0],
            y=y_test_3d_pca[:, 1],
            z=y_test_3d_pca[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in test_preds],
                symbol=[global_marker_dict[t] for t in test_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(test_preds):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(test_labels):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_pca.update_layout(
            title=f'Test Set Clusters (PCA, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_test.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_test.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_test.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600
        )
        fig_pca.write_html(os.path.join(save_folder, 'test_clusters_pca_3d.html'))


    if train_preds is not None:
        if y_train.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_train_3d_pca = pca_viz.fit_transform(y_train)
        else:
            y_train_3d_pca = y_train

        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter3d(
            x=y_train_3d_pca[:, 0],
            y=y_train_3d_pca[:, 1],
            z=y_train_3d_pca[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in train_preds],
                symbol=[global_marker_dict[t] for t in train_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(train_preds):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(train_labels):
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_pca.update_layout(
            title=f'Train Set Clusters (PCA, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title='Dimension 1' if y_train.shape[1] > 3 else 'Feature 1',
                yaxis_title='Dimension 2' if y_train.shape[1] > 3 else 'Feature 2',
                zaxis_title='Dimension 3' if y_train.shape[1] > 3 else 'Feature 3'
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_pca.write_html(os.path.join(save_folder, 'train_clusters_pca_3d.html'))


    if train_preds is not None:
        Title = f'{method_name}_Train_Clusters_GPS_3D.html'
        fig_gps_train = go.Figure()
        fig_gps_train.add_trace(go.Scatter3d(
            x=GPS_tr[:, 0],
            y=GPS_tr[:, 1],
            z=GPS_tr[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in train_preds],
                symbol=[global_marker_dict[t] for t in train_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(train_preds):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(train_labels):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_gps_train.update_layout(
            title=f'{method_name} Train Clusters (GPS, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title=comp_cols[0],
                yaxis_title=comp_cols[1],
                zaxis_title=comp_cols[2]
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_gps_train.write_html(os.path.join(save_folder, Title))

    if test_preds is not None:
        Title = f'{method_name}_Test_Clusters_GPS_3D.html'
        fig_gps_test = go.Figure()
        fig_gps_test.add_trace(go.Scatter3d(
            x=GPS_ts[:, 0],
            y=GPS_ts[:, 1],
            z=GPS_ts[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in test_preds],
                symbol=[global_marker_dict[t] for t in test_labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(test_preds):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(test_labels):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_gps_test.update_layout(
            title=f'{method_name} Test Clusters (GPS, Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title=comp_cols[0],
                yaxis_title=comp_cols[1],
                zaxis_title=comp_cols[2]
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_gps_test.write_html(os.path.join(save_folder, Title))

    # Monotonic trends calculation for original predictions
    all_preds = np.zeros(len(labels), dtype=int)
    if train_preds is not None:
        all_preds[train_indices] = train_preds
    if test_preds is not None:
        all_preds[test_indices] = test_preds

    # Find optimal ordering based on predictions only
    optimal_mapping = find_optimal_cluster_ordering(merged, all_preds, n_clusters)
    remapped_preds = np.array([optimal_mapping.get(p, p) for p in all_preds])

    # Compute trends
    trend_scores = compute_monotonic_trends(merged, remapped_preds)
    sorted_features = sorted(trend_scores, key=lambda x: abs(trend_scores[x]), reverse=True)[:3]

    # Prepare monotonic results
    monotonic_results = {}
    comp = merged.copy()
    comp['Cluster'] = remapped_preds
    for idx, feature in enumerate(sorted_features, 1):
        monotonic_results[f'feature{idx}'] = feature
        monotonic_results[f'corr{idx}'] = trend_scores[feature]
        means = comp.groupby('Cluster')[feature].mean()
        for cluster in range(n_clusters):
            monotonic_results[f'mean{idx}_{cluster}'] = means.get(cluster, np.nan)

    # For PCA predictions
    all_pca_preds = np.zeros(len(labels), dtype=int)
    if pca_train_preds is not None:
        all_pca_preds[train_indices] = pca_train_preds
    if pca_test_preds is not None:
        all_pca_preds[test_indices] = pca_test_preds

    optimal_mapping_pca = find_optimal_cluster_ordering(merged, all_pca_preds, n_clusters)
    remapped_pca_preds = np.array([optimal_mapping_pca.get(p, p) for p in all_pca_preds])

    trend_scores_pca = compute_monotonic_trends(merged, remapped_pca_preds)
    sorted_features_pca = sorted(trend_scores_pca, key=lambda x: abs(trend_scores_pca[x]), reverse=True)[:3]

    for idx, feature in enumerate(sorted_features_pca, 1):
        monotonic_results[f'feature{idx}_pca'] = feature
        monotonic_results[f'corr{idx}_pca'] = trend_scores_pca[feature]
        means = comp.groupby('Cluster')[feature].mean()
        comp['Cluster'] = remapped_pca_preds  # Update cluster for means
        means = comp.groupby('Cluster')[feature].mean()
        for cluster in range(n_clusters):
            monotonic_results[f'mean{idx}_{cluster}_pca'] = means.get(cluster, np.nan)

    # 3D plot of top 3 monotonic features (original predictions)
    if len(sorted_features) == 3:
        f1, f2, f3 = sorted_features
        Title = f'{method_name}_Top3_Monotonic_Features_3D.html'
        fig_mono = go.Figure()
        fig_mono.add_trace(go.Scatter3d(
            x=merged[f1].values,
            y=merged[f2].values,
            z=merged[f3].values,
            mode='markers',
            marker=dict(
                size=6,
                color=[global_color_dict[p] for p in remapped_preds],
                symbol=[global_marker_dict[t] for t in labels],
                opacity=0.8,
                line=dict(color='black', width=0.5)
            ),
            showlegend=False
        ))

        for pred_label in np.unique(remapped_preds):
            fig_mono.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}',
                showlegend=True
            ))

        for true_label in np.unique(labels):
            fig_mono.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label],
                            line=dict(color='black', width=1)),
                name=label_dict[true_label],
                showlegend=True
            ))

        fig_mono.update_layout(
            title=f'{method_name} Top 3 Monotonic Features (Colored by Predicted, Marked by True)',
            scene=dict(
                xaxis_title=f1,
                yaxis_title=f2,
                zaxis_title=f3
            ),
            legend=dict(
                itemsizing='constant',
                groupclick='toggleitem'
            ),
            margin=dict(l=0, r=0, b=0, t=40),
            scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1)),
            width=800,
            height=600,
            legend_title_text='Legend'
        )
        fig_mono.write_html(os.path.join(save_folder, Title))

    # Save clustering results to Excel (Sheet1 only)
    clustering_file = os.path.join(results_dir, 'clustering_results.xlsx')
    exists = os.path.exists(clustering_file)
    if exists:
        with pd.ExcelFile(clustering_file) as xls:
            df_cluster = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_cluster['method'] == method_name) | df_cluster['method'].str.startswith(method_name + ' run')
        run_count = len(df_cluster[matching]) + 1
    else:
        df_cluster = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_cluster = pd.DataFrame([{'method': final_method, **clustering_results}])
    if df_cluster.empty:
        df_cluster = new_row_cluster
    else:
        df_cluster = pd.concat([df_cluster, new_row_cluster], ignore_index=True)
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a':
        writer_kwargs['if_sheet_exists'] = 'replace'
    with pd.ExcelWriter(clustering_file, **writer_kwargs) as writer:
        df_cluster.to_excel(writer, sheet_name='Sheet1', index=False)

    # Save classification results to Excel (Sheet1 only)
    classification_file = os.path.join(results_dir, 'classification_results.xlsx')
    exists = os.path.exists(classification_file)
    if exists:
        with pd.ExcelFile(classification_file) as xls:
            df_classif = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_classif['method'] == method_name) | df_classif['method'].str.startswith(method_name + ' run')
        run_count = len(df_classif[matching]) + 1
    else:
        df_classif = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_classif = pd.DataFrame([{'method': final_method, **classification_results}])
    if df_classif.empty:
        df_classif = new_row_classif
    else:
        df_classif = pd.concat([df_classif, new_row_classif], ignore_index=True)
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a':
        writer_kwargs['if_sheet_exists'] = 'replace'
    with pd.ExcelWriter(classification_file, **writer_kwargs) as writer:
        df_classif.to_excel(writer, sheet_name='Sheet1', index=False)

    # Save monotonic results to Excel (Sheet1 only)
    monotonic_file = os.path.join(results_dir, 'monotonic_results.xlsx')
    exists = os.path.exists(monotonic_file)
    if exists:
        with pd.ExcelFile(monotonic_file) as xls:
            df_monotonic = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df_monotonic['method'] == method_name) | df_monotonic['method'].str.startswith(method_name + ' run')
        run_count = len(df_monotonic[matching]) + 1
    else:
        df_monotonic = pd.DataFrame()
        run_count = 1

    if run_count > 1:
        final_method = f"{method_name} run{run_count}"
    else:
        final_method = method_name

    new_row_monotonic = pd.DataFrame([{'method': final_method, **monotonic_results}])
    if df_monotonic.empty:
        df_monotonic = new_row_monotonic
    else:
        df_monotonic = pd.concat([df_monotonic, new_row_monotonic], ignore_index=True)
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a':
        writer_kwargs['if_sheet_exists'] = 'replace'
    with pd.ExcelWriter(monotonic_file, **writer_kwargs) as writer:
        df_monotonic.to_excel(writer, sheet_name='Sheet1', index=False)

    return clustering_results, pca_train_preds, pca_test_preds



import pdb

def preprocess_and_store_hdf5(
    root_dir, log_dir, person_list, PREPROCESS_DIR, LOGS_DIR,
    IMG_SIZE, CLIP_LEN, name_mapping, game="TargetGame",
    perm=None, log_fps=30, image_fps=30, augment_dir=None, nan_map=None, scale_ind=[20,21], overlap=30
,lab_list = ['baseline','iterativeconvergence1', 'testblock1','iterativeconvergence2' ,'testblock2'] ):
    os.makedirs(PREPROCESS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    if augment_dir:
        os.makedirs(augment_dir, exist_ok=True)
    label_list = list(Fname_cat.values())
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # ---------- 1. Collect logs for global normalization ----------
    all_logs = []
    g_name = game_dict.get(game,game)  # assumes defined elsewhere
    for person in person_list:
        path = os.path.join(log_dir, f"{g_name}.pkl")
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            log_files = pickle.load(f)

        subfolders = (
            lab_list
            if root_dir is None
            else [f for f in os.listdir(os.path.join(root_dir, person, game))
                  if os.path.isdir(os.path.join(root_dir, person, game, f))]
        )
        
        for subfolder in subfolders:
            subfolder_lower = subfolder.lower()
            category = [ph for ph in lab_list if ph in subfolder_lower][0]
            category = Fname_cat[category]

            # Find log file for this person/category
            
            matching_files = [
                                file for file in log_files
                                if (person in file.iloc[0, -1]) and (label_list.index(category) == file.iloc[0, -2])
                            ]
            for log_file in matching_files:
                log_df = log_file.iloc[:, :-2]  # drop person/category cols
                feature_cols = log_df.columns[1:]  # drop 'Timestamp'
                all_logs.append(log_df[feature_cols].values)

    # Global stats
    # import numpy as np

    if all_logs:
        all_logs = np.vstack(all_logs)
        
        # 1. Calculate the Median (Q2) for centering
        global_median = np.nanmedian(all_logs, axis=0)
        global_max = np.nanmax(all_logs, axis=0)
        
        # 2. Calculate the 25th percentile (Q1)
        global_q1 = np.nanpercentile(all_logs, 25, axis=0)
        
        # 3. Calculate the 75th percentile (Q3)
        global_q3 = np.nanpercentile(all_logs, 75, axis=0)
        
        # 4. Calculate the Interquartile Range (IQR) for scaling
        global_iqr = global_q3 - global_q1
        
        # 5. Handle the edge case of IQR being zero to prevent division by zero
        # Replace 0s with 1s to make scaling safe (standard practice)
        global_iqr = np.where(global_iqr == 0, 1, global_iqr)

        # Variables for robust scaling are: global_median and global_iqr
    else:
        global_mean = np.zeros((1,))
        global_std = np.ones((1,))
        global_max = np.ones((1,))

    # ---------- 2. Process each person ----------
    for person in tqdm(person_list, desc="Processing persons"):
        anonymized_person = name_mapping.get(person, person)
        g_name = game_dict.get(game,game)

        if root_dir is not None:
            game_path = os.path.join(root_dir, person, game)
            if not os.path.exists(game_path):
                print(f"⚠️ Missing game folder for {person}: {game_path}")
                continue
            subfolders = [f for f in os.listdir(game_path)
                          if os.path.isdir(os.path.join(game_path, f))]
        else:
            subfolders = lab_list

        for subfolder in subfolders:
            subfolder_lower = subfolder.lower()
            category = [ph for ph in lab_list if ph in subfolder_lower][0]
            category = Fname_cat[category]

            # ---------- 2a. Load images ----------
            image_files = []
            has_images = False
            if root_dir is not None:
                subfolder_path = os.path.join(game_path, subfolder)
                image_files = sorted(
                    glob.glob(os.path.join(subfolder_path, "*.[pj][np][gG]*"))
                )
                if not image_files:
                    print(f"⚠️ No images found in {subfolder_path}")
                else:
                    has_images = True
                    original_fps = 30  # As specified, images collected at 30 fps
                    step = max(1, int(round(original_fps / image_fps)))
                    image_files = image_files[::step]

            # ---------- 2b. Load logs ----------
            path = os.path.join(log_dir, f"{g_name}.pkl")
            if not os.path.exists(path):
                print(f"⚠️ Log file not found for {person}/{category}")
                continue
            with open(path, "rb") as f:
                log_files = pickle.load(f)

            matching_files = [
                                file for file in log_files
                                if (person in file.iloc[0, -1]) and (label_list.index(category) == file.iloc[0, -2])
                            ]
            for log_file in matching_files:
                log_df = log_file.iloc[:, :-2]  # drop person/category cols
                timestamps = log_df["Timestamp"].values.astype(float)
                feature_values = log_df.drop(columns=["Timestamp"]).values

                # ---------- 2c. Resample logs to log_fps ----------
                # ---------- 2c. Resample logs to log_fps ----------
                if len(timestamps) > 1:
                    t_start, t_end = timestamps[0], timestamps[-1]
                    num_samples = int(np.floor((t_end - t_start) * log_fps)) + 1
                    target_times = np.linspace(t_start, t_end, num_samples)

                    resampled_features = np.zeros((len(target_times), feature_values.shape[1]))
                    
                    for j in range(feature_values.shape[1]):
                        if j in scale_ind:
                            # For scale_ind columns, use max resampling
                            # Create bins for max aggregation
                            bins = np.linspace(t_start, t_end, num_samples + 1)
                            digitized = np.digitize(timestamps, bins)
                            for i in range(len(target_times)):
                                mask = digitized == (i + 1)
                                if np.any(mask):
                                    resampled_features[i, j] = np.max(feature_values[mask, j])
                                else:
                                    resampled_features[i, j] = 0  # or another default value if needed
                        else:
                            # For other columns, use interpolation
                            resampled_features[:, j] = np.interp(
                                target_times, timestamps, feature_values[:, j]
                            )
                else:
                    target_times = timestamps
                    resampled_features = feature_values

                # Replace with normalized values, excluding scale_ind columns
                norm_features = np.copy(resampled_features)
                for j in range(resampled_features.shape[1]):
                    if j not in scale_ind:
                        norm_features[:, j] = (resampled_features[:, j] - global_median[j]) / global_iqr[j]

                replacement = global_max * 1.5
                if nan_map is not None:
                    replacement = global_max * nan_map
                norm_features = np.where(np.isnan(norm_features),
                                        replacement, norm_features)

                # Calculate clip lengths for alignment
                if has_images:
                    image_clip_len = CLIP_LEN
                    log_clip_len = max(1, int(round(CLIP_LEN * log_fps / image_fps)))
                else:
                    image_clip_len = None
                    log_clip_len = CLIP_LEN

                # Compute overlaps
                log_overlap = int(round(overlap * log_fps / image_fps))
                log_stride = log_clip_len - log_overlap

                # ---------- 2d. Split logs into clips ----------
                log_clips, timestamps_clips = [], []
                for start_idx in range(0, len(target_times) - log_clip_len + 1, log_stride):
                    seg_times = target_times[start_idx:start_idx + log_clip_len]
                    seg_values = norm_features[start_idx:start_idx + log_clip_len]
                    log_clips.append(seg_values)
                    timestamps_clips.append(seg_times)

                # ---------- 2e. Save logs ----------
                log_h5_path = os.path.join(LOGS_DIR,
                                        f"{anonymized_person}_{category}_logs.h5")
                with h5py.File(log_h5_path, "w") as f_log:
                    f_log.create_dataset("logs", data=np.stack(log_clips, axis=0),
                                        dtype="float32")
                    f_log.create_dataset("timestamps",
                                        data=np.stack(timestamps_clips, axis=0),
                                        dtype="float32")
                    f_log.attrs["person"] = anonymized_person
                    f_log.attrs["category"] = category
                    f_log.attrs["num_clips"] = len(log_clips)
                    f_log.attrs["clip_len"] = log_clip_len
                print(f"💾 Saved {len(log_clips)} logs for {anonymized_person}/{category}")

            # ---------- 2f. Split images into clips (if available) ----------
            clips = []
            aug_clips = []
            if has_images:
                image_overlap = overlap
                image_stride = image_clip_len - image_overlap
                for start_idx in range(0, len(image_files) - image_clip_len + 1, image_stride):
                    clip_files = image_files[start_idx:start_idx + image_clip_len]

                    # Original clip
                    clip = torch.stack([
                        transform(Image.open(f).convert("RGB"))
                        for f in clip_files
                    ])
                    if perm is not None:
                        clip = clip.view(image_clip_len, -1)[:, perm] \
                                 .view(image_clip_len, 3, IMG_SIZE, IMG_SIZE)
                    clips.append(clip.numpy())

                    # Augmented clip if augment_dir provided
                    if augment_dir:
                        # Sample augmentation parameters once per clip
                        cj = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
                        _,brightness_factor, contrast_factor, saturation_factor, hue_factor = cj.get_params(
                            cj.brightness, cj.contrast, cj.saturation, cj.hue
                        )
                        do_flip = random.random() < 0.5
                        rotation_degrees = random.uniform(-10, 10)

                        aug_clip_list = []
                        for f in clip_files:
                            img = Image.open(f).convert("RGB")
                            if do_flip:
                                img = TF.hflip(img)
                            img = TF.rotate(img, rotation_degrees)
                            img = TF.adjust_brightness(img, brightness_factor)
                            img = TF.adjust_contrast(img, contrast_factor)
                            img = TF.adjust_saturation(img, saturation_factor)
                            img = TF.adjust_hue(img, hue_factor)
                            img = TF.resize(img, IMG_SIZE)
                            img = TF.center_crop(img, IMG_SIZE)
                            img = TF.to_tensor(img)
                            img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                            aug_clip_list.append(img)
                        aug_clip = torch.stack(aug_clip_list)
                        if perm is not None:
                            aug_clip = aug_clip.view(image_clip_len, -1)[:, perm] \
                                     .view(image_clip_len, 3, IMG_SIZE, IMG_SIZE)
                        aug_clips.append(aug_clip.numpy())

                # Save original images
                clip_h5_path = os.path.join(PREPROCESS_DIR,
                                            f"{anonymized_person}_{category}.h5")
                with h5py.File(clip_h5_path, "w") as f_clip:
                    f_clip.create_dataset("clips",
                                          data=np.stack(clips, axis=0),
                                          dtype="float32")
                    f_clip.attrs["person"] = anonymized_person
                    f_clip.attrs["category"] = category
                    f_clip.attrs["num_clips"] = len(clips)
                    f_clip.attrs["clip_len"] = image_clip_len
                    f_clip.attrs["img_size"] = IMG_SIZE
                print(f"💾 Saved {len(clips)} clips for {anonymized_person}/{category}")

                # Save augmented images if applicable
                if augment_dir and aug_clips:
                    aug_clip_h5_path = os.path.join(augment_dir,
                                                    f"{anonymized_person}_{category}.h5")
                    with h5py.File(aug_clip_h5_path, "w") as f_aug:
                        f_aug.create_dataset("clips",
                                             data=np.stack(aug_clips, axis=0),
                                             dtype="float32")
                        f_aug.attrs["person"] = anonymized_person
                        f_aug.attrs["category"] = category
                        f_aug.attrs["num_clips"] = len(aug_clips)
                        f_aug.attrs["clip_len"] = image_clip_len
                        f_aug.attrs["img_size"] = IMG_SIZE
                    print(f"💾 Saved {len(aug_clips)} augmented clips for {anonymized_person}/{category}")


def preprocess_and_store_hdf5(
    root_dir, log_dir, person_list, PREPROCESS_DIR, LOGS_DIR,
    IMG_SIZE, CLIP_LEN, name_mapping, game="TargetGame",
    perm=None, log_fps=30, image_fps=30, augment_dir=None, nan_map=None, scale_ind=[20,21], overlap=30,
    lab_list=['baseline','iterativeconvergence1', 'testblock1','iterativeconvergence2', 'testblock2'],
    Fname_cat = {
    "baseline": 'baseline',
    'iterativeconvergence1':'iter1',
    'testblock1': "test1",
    'iterativeconvergence2':'iter2',
    'testblock2': "test2",
        }, drop_cols = ['Timestamp']                      
        ):
    os.makedirs(PREPROCESS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    if augment_dir:
        os.makedirs(augment_dir, exist_ok=True)

    label_list = list(Fname_cat.values())
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # ---------- 1. Collect logs for global normalization ----------
    all_logs = []
    g_name = game_dict.get(game,game)  # assumes defined elsewhere

    for person in person_list:
        path = os.path.join(log_dir, f"{g_name}.pkl")
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            log_files = pickle.load(f)

        subfolders = (
            lab_list
            if root_dir is None
            else [f for f in os.listdir(os.path.join(root_dir, person, game))
                  if os.path.isdir(os.path.join(root_dir, person, game, f))]
        )
        
        for subfolder in subfolders:
            subfolder_lower = subfolder.lower()
            category = next((ph for ph in lab_list if ph in subfolder_lower), None)
            if category is None:
                continue
            category = Fname_cat[category]

            # Find ALL matching log files
            matching_files = [
                file for file in log_files
                if (person in file['par'][0]) and (label_list.index(category) == file['label'][0])
            ]
            for log_file in matching_files:
                log_df = log_file.iloc[:, :-2]  # drop person/category cols
                feature_cols = log_df.columns.drop(drop_cols, errors='ignore')
                all_logs.append(log_df[feature_cols].values)

    # Global stats
    if all_logs:
        all_logs = np.vstack(all_logs)
        global_median = np.nanmedian(all_logs, axis=0)
        global_max = np.nanmax(all_logs, axis=0)
        global_q1 = np.nanpercentile(all_logs, 25, axis=0)
        global_q3 = np.nanpercentile(all_logs, 75, axis=0)
        global_iqr = global_q3 - global_q1
        global_iqr = np.where(global_iqr == 0, 1, global_iqr)
    else:
        global_median = np.zeros((1,))
        global_iqr = np.ones((1,))
        global_max = np.ones((1,))

    # ---------- 2. Process each person ----------
    for person in tqdm(person_list, desc="Processing persons"):
        anonymized_person = name_mapping.get(person, person)
        g_name = game_dict.get(game,game)

        if root_dir is not None:
            game_path = os.path.join(root_dir, person, game)
            if not os.path.exists(game_path):
                print(f"Warning: Missing game folder for {person}: {game_path}")
                continue
            subfolders = [f for f in os.listdir(game_path)
                          if os.path.isdir(os.path.join(game_path, f))]
        else:
            subfolders = lab_list

        for subfolder in subfolders:
            subfolder_lower = subfolder.lower()
            category = next((ph for ph in lab_list if ph in subfolder_lower), None)
            if category is None:
                continue
            category = Fname_cat[category]

            # ---------- 2a. Load images ----------
            image_files = []
            has_images = False
            if root_dir is not None:
                subfolder_path = os.path.join(game_path, subfolder)
                image_files = sorted(
                    glob.glob(os.path.join(subfolder_path, "*.[pj][np][gG]*"))
                )
                if not image_files:
                    print(f"Warning: No images found in {subfolder_path}")
                else:
                    has_images = True
                    original_fps = 30
                    step = max(1, int(round(original_fps / image_fps)))
                    image_files = image_files[::step]

            # ---------- 2b. Load ALL matching logs ----------
            path = os.path.join(log_dir, f"{g_name}.pkl")
            if not os.path.exists(path):
                print(f"Warning: Log file not found for {person}/{category}")
                continue
            with open(path, "rb") as f:
                log_files = pickle.load(f)

            matching_files = [
                file for file in log_files
                if (person in file['par'][0]) and (label_list.index(category) == file['label'][0])
            ]

            # Collect ALL clips from ALL matching log files
            all_log_clips = []
            all_timestamps_clips = []

            for log_file in matching_files:
                log_df = log_file.iloc[:, :-2]
                timestamps = log_df["Timestamp"].values.astype(float)
                feature_values = log_df.drop(columns=["Timestamp"]).values

                # ---------- 2c. Resample logs to log_fps ----------
                if len(timestamps) > 1:
                    t_start, t_end = timestamps[0], timestamps[-1]
                    num_samples = int(np.floor((t_end - t_start) * log_fps)) + 1
                    target_times = np.linspace(t_start, t_end, num_samples)

                    resampled_features = np.zeros((len(target_times), feature_values.shape[1]))
                    
                    for j in range(feature_values.shape[1]):
                        if j in scale_ind:
                            bins = np.linspace(t_start, t_end, num_samples + 1)
                            digitized = np.digitize(timestamps, bins)
                            for i in range(len(target_times)):
                                mask = digitized == (i + 1)
                                if np.any(mask):
                                    resampled_features[i, j] = np.max(feature_values[mask, j])
                                else:
                                    resampled_features[i, j] = 0
                        else:
                            resampled_features[:, j] = np.interp(
                                target_times, timestamps, feature_values[:, j]
                            )
                else:
                    target_times = timestamps
                    resampled_features = feature_values

                # Normalize
                norm_features = np.copy(resampled_features)
                for j in range(resampled_features.shape[1]):
                    if j not in scale_ind:
                        norm_features[:, j] = (resampled_features[:, j] - global_median[j]) / global_iqr[j]

                replacement = global_max * 1.5
                if nan_map is not None:
                    replacement = global_max * nan_map
                norm_features = np.where(np.isnan(norm_features), replacement, norm_features)

                # Clip length
                if has_images:
                    image_clip_len = CLIP_LEN
                    log_clip_len = max(1, int(round(CLIP_LEN * log_fps / image_fps)))
                else:
                    image_clip_len = None
                    log_clip_len = CLIP_LEN

                # Overlap & stride
                log_overlap = int(round(overlap * log_fps / image_fps))
                log_stride = log_clip_len - log_overlap

                # ---------- 2d. Split into clips (discard incomplete) ----------
                for start_idx in range(0, len(target_times) - log_clip_len + 1, log_stride):
                    seg_times = target_times[start_idx:start_idx + log_clip_len]
                    seg_values = norm_features[start_idx:start_idx + log_clip_len]
                    all_log_clips.append(seg_values)
                    all_timestamps_clips.append(seg_times)

            # ---------- 2e. Save ALL logs in ONE file ----------
            if all_log_clips:
                log_h5_path = os.path.join(LOGS_DIR, f"{anonymized_person}_{category}_logs.h5")
                with h5py.File(log_h5_path, "w") as f_log:
                    f_log.create_dataset("logs", data=np.stack(all_log_clips, axis=0), dtype="float32")
                    f_log.create_dataset("timestamps", data=np.stack(all_timestamps_clips, axis=0), dtype="float32")
                    f_log.attrs["person"] = anonymized_person
                    f_log.attrs["category"] = category
                    f_log.attrs["num_clips"] = len(all_log_clips)
                    f_log.attrs["clip_len"] = log_clip_len
                print(f"Saved {len(all_log_clips)} log clips for {anonymized_person}/{category}")

            # ---------- 2f. Split images into clips (if available) ----------
            clips = []
            aug_clips = []
            if has_images:
                image_overlap = overlap
                image_stride = image_clip_len - image_overlap
                for start_idx in range(0, len(image_files) - image_clip_len + 1, image_stride):
                    clip_files = image_files[start_idx:start_idx + image_clip_len]

                    # Original clip
                    clip = torch.stack([
                        transform(Image.open(f).convert("RGB"))
                        for f in clip_files
                    ])
                    if perm is not None:
                        clip = clip.view(image_clip_len, -1)[:, perm].view(image_clip_len, 3, IMG_SIZE, IMG_SIZE)
                    clips.append(clip.numpy())

                    # Augmented clip
                    if augment_dir:
                        cj = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
                        _, brightness_factor, contrast_factor, saturation_factor, hue_factor = cj.get_params(
                            cj.brightness, cj.contrast, cj.saturation, cj.hue
                        )
                        do_flip = random.random() < 0.5
                        rotation_degrees = random.uniform(-10, 10)

                        aug_clip_list = []
                        for f in clip_files:
                            img = Image.open(f).convert("RGB")
                            if do_flip:
                                img = TF.hflip(img)
                            img = TF.rotate(img, rotation_degrees)
                            img = TF.adjust_brightness(img, brightness_factor)
                            img = TF.adjust_contrast(img, contrast_factor)
                            img = TF.adjust_saturation(img, saturation_factor)
                            img = TF.adjust_hue(img, hue_factor)
                            img = TF.resize(img, IMG_SIZE)
                            img = TF.center_crop(img, IMG_SIZE)
                            img = TF.to_tensor(img)
                            img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                            aug_clip_list.append(img)
                        aug_clip = torch.stack(aug_clip_list)
                        if perm is not None:
                            aug_clip = aug_clip.view(image_clip_len, -1)[:, perm].view(image_clip_len, 3, IMG_SIZE, IMG_SIZE)
                        aug_clips.append(aug_clip.numpy())

                # Save original images
                clip_h5_path = os.path.join(PREPROCESS_DIR, f"{anonymized_person}_{category}.h5")
                with h5py.File(clip_h5_path, "w") as f_clip:
                    f_clip.create_dataset("clips", data=np.stack(clips, axis=0), dtype="float32")
                    f_clip.attrs["person"] = anonymized_person
                    f_clip.attrs["category"] = category
                    f_clip.attrs["num_clips"] = len(clips)
                    f_clip.attrs["clip_len"] = image_clip_len
                    f_clip.attrs["img_size"] = IMG_SIZE
                print(f"Saved {len(clips)} image clips for {anonymized_person}/{category}")

                # Save augmented
                if augment_dir and aug_clips:
                    aug_clip_h5_path = os.path.join(augment_dir, f"{anonymized_person}_{category}.h5")
                    with h5py.File(aug_clip_h5_path, "w") as f_aug:
                        f_aug.create_dataset("clips", data=np.stack(aug_clips, axis=0), dtype="float32")
                        f_aug.attrs["person"] = anonymized_person
                        f_aug.attrs["category"] = category
                        f_aug.attrs["num_clips"] = len(aug_clips)
                        f_aug.attrs["clip_len"] = image_clip_len
                        f_aug.attrs["img_size"] = IMG_SIZE
                    print(f"Saved {len(aug_clips)} augmented clips for {anonymized_person}/{category}")







import os
import glob
import pickle
import random
import numpy as np
import pandas as pd
import h5py
import torch
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm

def preprocess_and_store_hdf5(
    root_dir, log_dir, person_list, PREPROCESS_DIR, LOGS_DIR,
    IMG_SIZE, CLIP_LEN, name_mapping, game="TargetGame",
    perm=None, log_fps=30, image_fps=30, augment_dir=None, nan_map=None, scale_ind=[20,21], overlap=30,
    lab_list=['baseline','iterativeconvergence1', 'testblock1','iterativeconvergence2', 'testblock2'],
    Fname_cat = {
    "baseline": 'baseline',
    'iterativeconvergence1':'iter1',
    'testblock1': "test1",
    'iterativeconvergence2':'iter2',
    'testblock2': "test2",
        }, drop_cols = ['Timestamp'], trial_col=""                     
        ):
    os.makedirs(PREPROCESS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    if augment_dir:
        os.makedirs(augment_dir, exist_ok=True)

    label_list = list(Fname_cat.values())
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # ---------- 1. Collect logs for global normalization ----------
    all_logs = []
    all_trials =[]
    g_name = game_dict.get(game,game)  # assumes defined elsewhere

    for person in person_list:
        path = os.path.join(log_dir, f"{g_name}.pkl")
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            log_files = pickle.load(f)

        subfolders = (
            lab_list
            if root_dir is None
            else [f for f in os.listdir(os.path.join(root_dir, person, game))
                  if os.path.isdir(os.path.join(root_dir, person, game, f))]
        )
        
        for subfolder in subfolders:
            subfolder_lower = subfolder.lower()
            category = next((ph for ph in lab_list if ph in subfolder_lower), None)
            if category is None:
                continue
            category = Fname_cat[category]

            # Find ALL matching log files
            matching_files = [
                file for file in log_files
                if (person in file['par'][0]) and (label_list.index(category) == file['label'][0])
            ]
            
            for log_file in matching_files:
                log_df = log_file # drop person/category cols
                feature_cols = log_df.columns.drop(drop_cols, errors='ignore')
                if trial_col:
                    if trial_col in log_df.columns:
                        all_trials.append(log_df[trial_col].values)
                    else:
                        print(f"Warning: Trial column '{trial_col}' not found in log for {person}/{category}")
                        trial_col = None  # Disable trial collection if column is missing
                all_logs.append(log_df[feature_cols].values)

    # Global stats
    if all_logs:
        all_logs = np.vstack(all_logs)
        global_median = np.nanmedian(all_logs, axis=0)
        global_max = np.nanmax(all_logs, axis=0)
        global_q1 = np.nanpercentile(all_logs, 25, axis=0)
        global_q3 = np.nanpercentile(all_logs, 75, axis=0)
        global_iqr = global_q3 - global_q1
        global_iqr = np.where(global_iqr == 0, 1, global_iqr)
    else:
        global_median = np.zeros((1,))
        global_iqr = np.ones((1,))
        global_max = np.ones((1,))

    # ---------- 2. Process each person ----------
    for person in tqdm(person_list, desc="Processing persons"):
        anonymized_person = name_mapping.get(person, person)
        g_name = game_dict.get(game,game)

        if root_dir is not None:
            game_path = os.path.join(root_dir, person, game)
            if not os.path.exists(game_path):
                print(f"Warning: Missing game folder for {person}: {game_path}")
                continue
            subfolders = [f for f in os.listdir(game_path)
                          if os.path.isdir(os.path.join(game_path, f))]
        else:
            subfolders = lab_list

        for subfolder in subfolders:
            subfolder_lower = subfolder.lower()
            category = next((ph for ph in lab_list if ph in subfolder_lower), None)
            if category is None:
                continue
            category = Fname_cat[category]

            # ---------- 2a. Load images ----------
            image_files = []
            has_images = False
            if root_dir is not None:
                subfolder_path = os.path.join(game_path, subfolder)
                image_files = sorted(
                    glob.glob(os.path.join(subfolder_path, "*.[pj][np][gG]*"))
                )
                if not image_files:
                    print(f"Warning: No images found in {subfolder_path}")
                else:
                    has_images = True
                    original_fps = 30
                    step = max(1, int(round(original_fps / image_fps)))
                    image_files = image_files[::step]

            # ---------- 2b. Load ALL matching logs ----------
            path = os.path.join(log_dir, f"{g_name}.pkl")
            if not os.path.exists(path):
                print(f"Warning: Log file not found for {person}/{category}")
                continue
            with open(path, "rb") as f:
                log_files = pickle.load(f)

            matching_files = [
                file for file in log_files
                if (person in file['par'][0]) and (label_list.index(category) == file['label'][0])
            ]

            # Collect ALL clips from ALL matching log files
            all_log_clips = []
            all_timestamps_clips = []
            all_trial_clips = []
            for log_file in matching_files:
                log_df = log_file
                if trial_col:
                    if trial_col in log_df.columns:
                        trials=log_df[trial_col].values
                # Check if Timestamp column exists; if not, generate it using log_fps
                if "Timestamp" in log_df.columns:
                    timestamps = log_df["Timestamp"].values.astype(float)
                else:
                    timestamps = np.arange(len(log_df)) / float(log_fps)
                
                # Use errors='ignore' to prevent KeyError if 'Timestamp' is missing from df
                feature_values = log_df.drop(columns=drop_cols, errors='ignore').values

                # ---------- 2c. Resample logs to log_fps ----------
                if len(timestamps) > 1:
                    t_start, t_end = timestamps[0], timestamps[-1]
                    num_samples = int(np.floor((t_end - t_start) * log_fps)) + 1
                    target_times = np.linspace(t_start, t_end, num_samples)

                    resampled_features = np.zeros((len(target_times), feature_values.shape[1]))
                    
                    for j in range(feature_values.shape[1]):
                        if j in scale_ind:
                            bins = np.linspace(t_start, t_end, num_samples + 1)
                            digitized = np.digitize(timestamps, bins)
                            for i in range(len(target_times)):
                                mask = digitized == (i + 1)
                                if np.any(mask):
                                    resampled_features[i, j] = np.max(feature_values[mask, j])
                                else:
                                    resampled_features[i, j] = 0
                        else:
                            resampled_features[:, j] = np.interp(
                                target_times, timestamps, feature_values[:, j]
                            )
                else:
                    target_times = timestamps
                    resampled_features = feature_values

                # Normalize
                norm_features = np.copy(resampled_features)
                for j in range(resampled_features.shape[1]):
                    if j not in scale_ind:
                        norm_features[:, j] = (resampled_features[:, j] - global_median[j]) / global_iqr[j]

                replacement = global_max * 1.5
                if nan_map is not None:
                    replacement = global_max * nan_map
                norm_features = np.where(np.isnan(norm_features), replacement, norm_features)

                # Clip length
                if has_images:
                    image_clip_len = CLIP_LEN
                    log_clip_len = max(1, int(round(CLIP_LEN * log_fps / image_fps)))
                else:
                    image_clip_len = None
                    log_clip_len = CLIP_LEN

                # Overlap & stride
                log_overlap = int(round(overlap * log_fps / image_fps))
                log_stride = log_clip_len - log_overlap

                # ---------- 2d. Split into clips (discard incomplete) ----------
                for start_idx in range(0, len(target_times) - log_clip_len + 1, log_stride):
                    seg_times = target_times[start_idx:start_idx + log_clip_len]
                    seg_values = norm_features[start_idx:start_idx + log_clip_len]
                    trial_values = trials[start_idx:start_idx + log_clip_len] if trial_col else None
                    all_log_clips.append(seg_values)
                    all_timestamps_clips.append(seg_times)
                    if trial_col and trial_values is not None:
                        all_trial_clips.append(np.median(trial_values))  # Adjust the modulus value as needed

            # ---------- 2e. Save ALL logs in ONE file ----------
            if all_log_clips:
                log_h5_path = os.path.join(LOGS_DIR, f"{anonymized_person}_{category}_logs.h5")
                with h5py.File(log_h5_path, "w") as f_log:
                    f_log.create_dataset("logs", data=np.stack(all_log_clips, axis=0), dtype="float32")
                    f_log.create_dataset("timestamps", data=np.stack(all_timestamps_clips, axis=0), dtype="float32")
                    if trial_col and all_trial_clips:
                        f_log.create_dataset("trials", data=np.array(all_trial_clips), dtype="int32")
                    f_log.attrs["person"] = anonymized_person
                    f_log.attrs["category"] = category
                    f_log.attrs["num_clips"] = len(all_log_clips)
                    f_log.attrs["clip_len"] = log_clip_len
                    
                print(f"Saved {len(all_log_clips)} log clips for {anonymized_person}/{category}")

            # ---------- 2f. Split images into clips (if available) ----------
            clips = []
            aug_clips = []
            if has_images:
                image_overlap = overlap
                image_stride = image_clip_len - image_overlap
                for start_idx in range(0, len(image_files) - image_clip_len + 1, image_stride):
                    clip_files = image_files[start_idx:start_idx + image_clip_len]

                    # Original clip
                    clip = torch.stack([
                        transform(Image.open(f).convert("RGB"))
                        for f in clip_files
                    ])
                    if perm is not None:
                        clip = clip.view(image_clip_len, -1)[:, perm].view(image_clip_len, 3, IMG_SIZE, IMG_SIZE)
                    clips.append(clip.numpy())

                    # Augmented clip
                    if augment_dir:
                        cj = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
                        _, brightness_factor, contrast_factor, saturation_factor, hue_factor = cj.get_params(
                            cj.brightness, cj.contrast, cj.saturation, cj.hue
                        )
                        do_flip = random.random() < 0.5
                        rotation_degrees = random.uniform(-10, 10)

                        aug_clip_list = []
                        for f in clip_files:
                            img = Image.open(f).convert("RGB")
                            if do_flip:
                                img = TF.hflip(img)
                            img = TF.rotate(img, rotation_degrees)
                            img = TF.adjust_brightness(img, brightness_factor)
                            img = TF.adjust_contrast(img, contrast_factor)
                            img = TF.adjust_saturation(img, saturation_factor)
                            img = TF.adjust_hue(img, hue_factor)
                            img = TF.resize(img, IMG_SIZE)
                            img = TF.center_crop(img, IMG_SIZE)
                            img = TF.to_tensor(img)
                            img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                            aug_clip_list.append(img)
                        aug_clip = torch.stack(aug_clip_list)
                        if perm is not None:
                            aug_clip = aug_clip.view(image_clip_len, -1)[:, perm].view(image_clip_len, 3, IMG_SIZE, IMG_SIZE)
                        aug_clips.append(aug_clip.numpy())

                # Save original images
                clip_h5_path = os.path.join(PREPROCESS_DIR, f"{anonymized_person}_{category}.h5")
                with h5py.File(clip_h5_path, "w") as f_clip:
                    f_clip.create_dataset("clips", data=np.stack(clips, axis=0), dtype="float32")
                    f_clip.attrs["person"] = anonymized_person
                    f_clip.attrs["category"] = category
                    f_clip.attrs["num_clips"] = len(clips)
                    f_clip.attrs["clip_len"] = image_clip_len
                    f_clip.attrs["img_size"] = IMG_SIZE
                print(f"Saved {len(clips)} image clips for {anonymized_person}/{category}")

                # Save augmented
                if augment_dir and aug_clips:
                    aug_clip_h5_path = os.path.join(augment_dir, f"{anonymized_person}_{category}.h5")
                    with h5py.File(aug_clip_h5_path, "w") as f_aug:
                        f_aug.create_dataset("clips", data=np.stack(aug_clips, axis=0), dtype="float32")
                        f_aug.attrs["person"] = anonymized_person
                        f_aug.attrs["category"] = category
                        f_aug.attrs["num_clips"] = len(aug_clips)
                        f_aug.attrs["clip_len"] = image_clip_len
                        f_aug.attrs["img_size"] = IMG_SIZE
                    print(f"Saved {len(aug_clips)} augmented clips for {anonymized_person}/{category}")







label_change = {
    0: 0,
    1: 3,
    2: 1,
    3: 4,
    3: 2
}



import os
import glob
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, silhouette_score
from scipy.stats import spearmanr

# Helper function to calculate Spearman correlation for clustering
def get_spearman(preds, vals):
    if vals is None or len(vals) == 0: 
        return None
    try:
        df_s = pd.DataFrame({'c': preds, 'v': vals})
        means = df_s.groupby('c')['v'].mean().sort_values()
        rank_map = {c: i for i, c in enumerate(means.index)}
        ranked_preds = df_s['c'].map(rank_map)
        rho, _ = spearmanr(ranked_preds, df_s['v'])
        return rho
    except:
        return None

def evaluate_clustering(
    method_name, save_folder, outputs1, outputs2, comp_file, comp_cols,
    results_dir, name_mapping, n_clusters=3,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    save_excel=True 
):
    
    os.makedirs(save_folder, exist_ok=True)
    clustering_results = {}

    # ------------------------------------------------------------------ #
    # Unpack
    # ------------------------------------------------------------------ #
    y_train, _ , train_indices, y_test, _ , test_indices = outputs1
    labels, persons = outputs2

    # ------------------------------------------------------------------ #
    # Build y_full with explicit indices
    # ------------------------------------------------------------------ #
    y_train_df = pd.DataFrame(y_train, index=train_indices,
                              columns=[f'f{i}' for i in range(y_train.shape[1])])
    y_test_df  = pd.DataFrame(y_test,  index=test_indices,
                              columns=y_train_df.columns)
    y_concat = pd.concat([y_train_df, y_test_df])
    y_full   = y_concat.sort_index().values 

    train_labels, test_labels = labels[train_indices], labels[test_indices]
    train_fil, test_fil = train_labels < 3, test_labels < 3
    train_labels, test_labels = train_labels[train_fil], test_labels[test_fil]

    # ------------------------------------------------------------------ #
    # temp_df creation
    # ------------------------------------------------------------------ #
    temp_df = pd.DataFrame({'par': persons, 'Label': labels,
                            'y_vec': list(y_full)})
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    comp_file['Label'] = comp_file['Label'].astype('int32')
    comp_file['par']   = comp_file['par'].astype(temp_df['par'].dtype)
    
    merged = temp_df.merge(comp_file, on=['par', 'Label'], how='left')
    GPS_equal = merged[comp_cols].values
    GPS_tr = GPS_equal[train_indices][train_fil]
    GPS_ts = GPS_equal[test_indices][test_fil]

    # ------------------------------------------------------------------ #
    # Re-create aligned y_train_raw / y_test_raw from merged
    # ------------------------------------------------------------------ #
    y_train_raw = np.stack(merged.iloc[train_indices]['y_vec'].values)[train_fil]
    y_test_raw  = np.stack(merged.iloc[test_indices]['y_vec'].values)[test_fil]

    # ------------------------------------------------------------------ #
    # K-Means on the *original* feature space
    # ------------------------------------------------------------------ #
    kmeans_raw = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    train_preds = kmeans_raw.fit_predict(y_train_raw)
    test_preds  = kmeans_raw.predict(y_test_raw)
    y_train = y_train_raw
    y_test = y_test_raw   
    
    # Common color and marker dictionaries
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    markers = ['circle', 'square', 'x', 'diamond', 'triangle-down', 'triangle-left', 'triangle-right', 'pentagon', 'star', 'hexagon']
    global_color_dict = {i: colors[i % len(colors)] for i in range(n_clusters)}
    global_marker_dict = {i: markers[i % len(markers)] for i in range(3)}
    
    # Metrics
    if train_preds is not None:
        clustering_results['n_k_train'] = len(np.unique(train_preds))
        clustering_results["silhouette_train"] = silhouette_score(y_train, train_preds) if len(set(train_preds)) > 1 else None
        clustering_results["cramers_v_train"] = cramers_v(train_labels, train_preds)
        clustering_results["spearman_train"] = get_spearman(train_preds, GPS_tr[:, 0]) if GPS_tr.shape[1] > 0 else None

    if test_preds is not None:
        clustering_results['n_k_test'] = len(np.unique(test_preds))
        clustering_results["silhouette_test"] = silhouette_score(y_test, test_preds) if len(set(test_preds)) > 1 else None
        clustering_results["cramers_v_test"] = cramers_v(test_labels, test_preds)
        clustering_results["spearman_test"] = get_spearman(test_preds, GPS_ts[:, 0]) if GPS_ts.shape[1] > 0 else None

    # PCA Metrics
    if y_train.shape[1] > 1:
        n_components = min(10, y_train.shape[1] - 1)
        pca = PCA(n_components=n_components, random_state=42)
        y_train_pca = pca.fit_transform(y_train)
        y_test_pca = pca.transform(y_test)

        kmeans_pca = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        pca_train_preds = kmeans_pca.fit_predict(y_train_pca)
        pca_test_preds = kmeans_pca.predict(y_test_pca)

        clustering_results['n_k_pca_train'] = len(np.unique(pca_train_preds))
        clustering_results["pca_silhouette_train"] = silhouette_score(y_train_pca, pca_train_preds) if len(set(pca_train_preds)) > 1 else None
        clustering_results["pca_cramers_v_train"] = cramers_v(train_labels, pca_train_preds)
        clustering_results["pca_spearman_train"] = get_spearman(pca_train_preds, GPS_tr[:, 0]) if GPS_tr.shape[1] > 0 else None

        clustering_results['n_k_pca_test'] = len(np.unique(pca_test_preds))
        clustering_results["pca_silhouette_test"] = silhouette_score(y_test_pca, pca_test_preds) if len(set(pca_test_preds)) > 1 else None
        clustering_results["pca_cramers_v_test"] = cramers_v(test_labels, pca_test_preds)
        clustering_results["pca_spearman_test"] = get_spearman(pca_test_preds, GPS_ts[:, 0]) if GPS_ts.shape[1] > 0 else None
    else:
        # Fallback if dims too low
        for k in ["silhouette_train", "cramers_v_train", "spearman_train", "silhouette_test", "cramers_v_test", "spearman_test"]:
            clustering_results[f"pca_{k}"] = clustering_results.get(k)
        pca_train_preds = train_preds
        pca_test_preds = test_preds

    # Classification
    classification_results = {}
    rf = RandomForestClassifier(random_state=42)
    rf.fit(y_train, train_labels)
    rf_train_preds = rf.predict(y_train)
    rf_test_preds = rf.predict(y_test)
    classification_results['rf_acc_train'] = accuracy_score(train_labels, rf_train_preds)
    classification_results['rf_prec_train'] = precision_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_rec_train'] = recall_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_f1_train'] = f1_score(train_labels, rf_train_preds, average='macro')
    classification_results['rf_acc_test'] = accuracy_score(test_labels, rf_test_preds)
    classification_results['rf_prec_test'] = precision_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_rec_test'] = recall_score(test_labels, rf_test_preds, average='macro')
    classification_results['rf_f1_test'] = f1_score(test_labels, rf_test_preds, average='macro')

    svm = SVC(random_state=42)
    svm.fit(y_train, train_labels)
    svm_train_preds = svm.predict(y_train)
    svm_test_preds = svm.predict(y_test)
    classification_results['svm_acc_train'] = accuracy_score(train_labels, svm_train_preds)
    classification_results['svm_prec_train'] = precision_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_rec_train'] = recall_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_f1_train'] = f1_score(train_labels, svm_train_preds, average='macro')
    classification_results['svm_acc_test'] = accuracy_score(test_labels, svm_test_preds)
    classification_results['svm_prec_test'] = precision_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_rec_test'] = recall_score(test_labels, svm_test_preds, average='macro')
    classification_results['svm_f1_test'] = f1_score(test_labels, svm_test_preds, average='macro')

    # PCA Classification Logic
    if y_train.shape[1] > 1:
        rf_pca = RandomForestClassifier(random_state=42)
        rf_pca.fit(y_train_pca, train_labels)
        rf_pca_train_preds = rf_pca.predict(y_train_pca)
        rf_pca_test_preds = rf_pca.predict(y_test_pca)
        classification_results['rf_pca_acc_train'] = accuracy_score(train_labels, rf_pca_train_preds)
        classification_results['rf_pca_prec_train'] = precision_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_rec_train'] = recall_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_f1_train'] = f1_score(train_labels, rf_pca_train_preds, average='macro')
        classification_results['rf_pca_acc_test'] = accuracy_score(test_labels, rf_pca_test_preds)
        classification_results['rf_pca_prec_test'] = precision_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_rec_test'] = recall_score(test_labels, rf_pca_test_preds, average='macro')
        classification_results['rf_pca_f1_test'] = f1_score(test_labels, rf_pca_test_preds, average='macro')

        svm_pca = SVC(random_state=42)
        svm_pca.fit(y_train_pca, train_labels)
        svm_pca_train_preds = svm_pca.predict(y_train_pca)
        svm_pca_test_preds = svm_pca.predict(y_test_pca)
        classification_results['svm_pca_acc_train'] = accuracy_score(train_labels, svm_pca_train_preds)
        classification_results['svm_pca_prec_train'] = precision_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_rec_train'] = recall_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_f1_train'] = f1_score(train_labels, svm_pca_train_preds, average='macro')
        classification_results['svm_pca_acc_test'] = accuracy_score(test_labels, svm_pca_test_preds)
        classification_results['svm_pca_prec_test'] = precision_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_rec_test'] = recall_score(test_labels, svm_pca_test_preds, average='macro')
        classification_results['svm_pca_f1_test'] = f1_score(test_labels, svm_pca_test_preds, average='macro')
    else:
        for model in ['rf', 'svm']:
            for metric in ['acc', 'prec', 'rec', 'f1']:
                for split in ['train', 'test']:
                    classification_results[f'{model}_pca_{metric}_{split}'] = classification_results[f'{model}_{metric}_{split}']

    # --- HTML Plots (PCA & GPS) ---
    if test_preds is not None:
        if y_test.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_test_3d_pca = pca_viz.fit_transform(y_test)
        elif y_test.shape[1] > 2:
            y_test_3d_pca = y_test
            fig_pca = go.Figure()
            fig_pca.add_trace(go.Scatter3d(
                x=y_test_3d_pca[:, 0], y=y_test_3d_pca[:, 1], z=y_test_3d_pca[:, 2],
                mode='markers',
                marker=dict(size=6, color=[global_color_dict[p] for p in test_preds],
                            symbol=[global_marker_dict[t] for t in test_labels],
                            opacity=0.8, line=dict(color='black', width=0.5)),
                showlegend=False
            ))
            for pred_label in np.unique(test_preds):
                fig_pca.add_trace(go.Scatter3d(
                    x=[None], y=[None], z=[None], mode='markers',
                    marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                    name=f'Pred {pred_label}', showlegend=True
                ))
            for true_label in np.unique(test_labels):
                fig_pca.add_trace(go.Scatter3d(
                    x=[None], y=[None], z=[None], mode='markers',
                    marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label], line=dict(color='black', width=1)),
                    name=label_dict[true_label], showlegend=True
                ))
            fig_pca.update_layout(title=f'Test Set Clusters (PCA, Colored by Predicted)', scene=dict(xaxis_title='Dim 1', yaxis_title='Dim 2', zaxis_title='Dim 3'), width=800, height=600)
            fig_pca.write_html(os.path.join(save_folder, 'test_clusters_pca_3d.html'))

    if train_preds is not None:
        if y_train.shape[1] > 3:
            pca_viz = PCA(n_components=3, random_state=42)
            y_train_3d_pca = pca_viz.fit_transform(y_train)
        elif y_train.shape[1] > 2:
            y_train_3d_pca = y_train
            fig_pca = go.Figure()
            fig_pca.add_trace(go.Scatter3d(
                x=y_train_3d_pca[:, 0], y=y_train_3d_pca[:, 1], z=y_train_3d_pca[:, 2],
                mode='markers',
                marker=dict(size=6, color=[global_color_dict[p] for p in train_preds],
                            symbol=[global_marker_dict[t] for t in train_labels],
                            opacity=0.8, line=dict(color='black', width=0.5)),
                showlegend=False
            ))
            for pred_label in np.unique(train_preds):
                fig_pca.add_trace(go.Scatter3d(
                    x=[None], y=[None], z=[None], mode='markers',
                    marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                    name=f'Pred {pred_label}', showlegend=True
                ))
            for true_label in np.unique(train_labels):
                fig_pca.add_trace(go.Scatter3d(
                    x=[None], y=[None], z=[None], mode='markers',
                    marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label], line=dict(color='black', width=1)),
                    name=label_dict[true_label], showlegend=True
                ))
            fig_pca.update_layout(title=f'Train Set Clusters (PCA, Colored by Predicted)', scene=dict(xaxis_title='Dim 1', yaxis_title='Dim 2', zaxis_title='Dim 3'), width=800, height=600)
            fig_pca.write_html(os.path.join(save_folder, 'train_clusters_pca_3d.html'))

    if train_preds is not None and GPS_tr.shape[1] >= 3:
        fig_gps_train = go.Figure()
        fig_gps_train.add_trace(go.Scatter3d(
            x=GPS_tr[:, 0], y=GPS_tr[:, 1], z=GPS_tr[:, 2],
            mode='markers',
            marker=dict(size=6, color=[global_color_dict[p] for p in train_preds],
                        symbol=[global_marker_dict[t] for t in train_labels],
                        opacity=0.8, line=dict(color='black', width=0.5)), showlegend=False
        ))
        for pred_label in np.unique(train_preds):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}', showlegend=True
            ))
        for true_label in np.unique(train_labels):
            fig_gps_train.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label], line=dict(color='black', width=1)),
                name=label_dict[true_label], showlegend=True
            ))
        fig_gps_train.update_layout(title=f'{method_name} Train Clusters (GPS)', scene=dict(xaxis_title=comp_cols[0], yaxis_title=comp_cols[1], zaxis_title=comp_cols[2]), width=800, height=600)
        fig_gps_train.write_html(os.path.join(save_folder, f'{method_name}_Train_Clusters_GPS_3D.html'))

    if test_preds is not None and GPS_ts.shape[1] >= 3:
        fig_gps_test = go.Figure()
        fig_gps_test.add_trace(go.Scatter3d(
            x=GPS_ts[:, 0], y=GPS_ts[:, 1], z=GPS_ts[:, 2],
            mode='markers',
            marker=dict(size=6, color=[global_color_dict[p] for p in test_preds],
                        symbol=[global_marker_dict[t] for t in test_labels],
                        opacity=0.8, line=dict(color='black', width=0.5)), showlegend=False
        ))
        for pred_label in np.unique(test_preds):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}', showlegend=True
            ))
        for true_label in np.unique(test_labels):
            fig_gps_test.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label], line=dict(color='black', width=1)),
                name=label_dict[true_label], showlegend=True
            ))
        fig_gps_test.update_layout(title=f'{method_name} Test Clusters (GPS)', scene=dict(xaxis_title=comp_cols[0], yaxis_title=comp_cols[1], zaxis_title=comp_cols[2]), width=800, height=600)
        fig_gps_test.write_html(os.path.join(save_folder, f'{method_name}_Test_Clusters_GPS_3D.html'))

    # --- Monotonic Trends ---
    merged_train_mask = np.isin(train_indices[train_fil], merged.index)
    merged_test_mask  = np.isin(test_indices[test_fil],  merged.index)
    all_preds = np.full(len(merged), -1, dtype=int)
    train_positions_in_merged = np.where(np.isin(merged.index, train_indices[train_fil]))[0]
    test_positions_in_merged  = np.where(np.isin(merged.index, test_indices[test_fil]))[0]
    all_preds[train_positions_in_merged] = train_preds[merged_train_mask]
    all_preds[test_positions_in_merged]  = test_preds[merged_test_mask]
    valid_mask = all_preds != -1
    all_preds = all_preds[valid_mask]
    merged_filtered = merged.iloc[valid_mask].reset_index(drop=True)
    
    optimal_mapping = find_optimal_cluster_ordering(merged_filtered, all_preds, n_clusters)
    remapped_preds = np.array([optimal_mapping.get(p, p) for p in all_preds])
    trend_scores = compute_monotonic_trends(merged_filtered, remapped_preds)
    sorted_features = sorted(trend_scores, key=lambda x: abs(trend_scores[x]), reverse=True)[:3]

    monotonic_results = {}
    comp = merged_filtered.copy()
    comp['Cluster'] = remapped_preds
    for idx, feature in enumerate(sorted_features, 1):
        monotonic_results[f'feature{idx}'] = feature
        monotonic_results[f'corr{idx}'] = trend_scores[feature]
        means = comp.groupby('Cluster')[feature].mean()
        for cluster in range(n_clusters):
            monotonic_results[f'mean{idx}_{cluster}'] = means.get(cluster, np.nan)

    # --- Monotonic Plotting ---
    if len(sorted_features) == 3:
        f1, f2, f3 = sorted_features
        fig_mono = go.Figure()
        fig_mono.add_trace(go.Scatter3d(
            x=merged_filtered[f1].values, y=merged_filtered[f2].values, z=merged_filtered[f3].values,
            mode='markers',
            marker=dict(size=6, color=[global_color_dict[p] for p in remapped_preds],
                        symbol=[global_marker_dict[t] for t in merged_filtered['Label'].values],
                        opacity=0.8, line=dict(color='black', width=0.5)), showlegend=False
        ))
        for pred_label in np.unique(remapped_preds):
            fig_mono.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                marker=dict(size=6, color=global_color_dict[pred_label], symbol='circle'),
                name=f'Pred {pred_label}', showlegend=True
            ))
        for true_label in np.unique(train_labels):
            fig_mono.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                marker=dict(size=6, color='lightgray', symbol=global_marker_dict[true_label], line=dict(color='black', width=1)),
                name=label_dict[true_label], showlegend=True
            ))
        fig_mono.update_layout(title=f'{method_name} Top 3 Monotonic Features', scene=dict(xaxis_title=f1, yaxis_title=f2, zaxis_title=f3), width=800, height=600)
        fig_mono.write_html(os.path.join(save_folder, f'{method_name}_Top3_Monotonic_Features_3D.html'))

    # ------------------------------------------------------------------ #
    # SAVE TO EXCEL (Controlled by Flag)
    # ------------------------------------------------------------------ #
    if save_excel:
        # Clustering
        clustering_file = os.path.join(results_dir, 'clustering_results.xlsx')
        _append_to_excel(clustering_file, method_name, clustering_results)

        # Classification
        classification_file = os.path.join(results_dir, 'classification_results.xlsx')
        _append_to_excel(classification_file, method_name, classification_results)

        # Monotonic
        monotonic_file = os.path.join(results_dir, 'monotonic_results.xlsx')
        _append_to_excel(monotonic_file, method_name, monotonic_results)

    # Return dictionary with all metrics combined for averaging
    combined_results = {**clustering_results, **classification_results, **monotonic_results}
    return combined_results, pca_train_preds, pca_test_preds

def _append_to_excel(file_path, method_name, results_dict):
    """Helper to append row to Excel."""
    exists = os.path.exists(file_path)
    if exists:
        with pd.ExcelFile(file_path) as xls:
            df = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df['method'] == method_name) | df['method'].str.startswith(method_name + ' run')
        run_count = len(df[matching]) + 1
    else:
        df = pd.DataFrame()
        run_count = 1

    final_method = f"{method_name} run{run_count}" if run_count > 1 else method_name
    new_row = pd.DataFrame([{'method': final_method, **results_dict}])
    
    df = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a': writer_kwargs['if_sheet_exists'] = 'replace'
    
    with pd.ExcelWriter(file_path, **writer_kwargs) as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)



def evaluate_multi_runs(
    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping, n_clusters=3,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'}
):
    print(f"Starting Multi-Run Evaluation for: {method_name}")
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    # Find all run files
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, 'clustering_outputs_run*.npz')))
    
    if not run_files:
        print(f"No multi-run files found in {SAVE_DIR_BASE}. Checking for single run...")
        single = os.path.join(SAVE_DIR_BASE, 'clustering_outputs.npz')
        if os.path.exists(single):
            run_files = [single]
        else:
            print("No output files found.")
            return

    all_metrics = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        # Robust Key Mapping
        if 'post_train_feats' in keys:
            y_train, p_train, i_train = loaded_data['post_train_feats'], loaded_data['post_train_preds'], loaded_data['post_train_idx']
            y_test, p_test, i_test = loaded_data['post_test_feats'], loaded_data['post_test_preds'], loaded_data['post_test_idx']
            labels, persons = loaded_data['labels'], loaded_data['persons']
        elif 'y_train_kmeans' in keys:
            y_train, p_train, i_train = loaded_data['y_train_kmeans'], loaded_data['train_kmeans_preds'], loaded_data['train_indices']
            y_test, p_test, i_test = loaded_data['y_test_kmeans'], loaded_data['test_kmeans_preds'], loaded_data['test_indices']
            labels, persons = loaded_data['labels'], loaded_data['persons']
        else:
            print(f"Skipping {npz_path}: Unknown key format.")
            continue

        outputs1 = (y_train, p_train, i_train, y_test, p_test, i_test)
        outputs2 = (labels, persons)
        
        # Define run-specific save folder for plots
        run_save_folder = os.path.join(SAVE_DIR_BASE, f"plots_run{i}")
        
        # Evaluate WITHOUT saving to Excel
        metrics, _, _ = evaluate_clustering(
            method_name, run_save_folder, outputs1, outputs2, 
            comp_file, comp_cols, results_dir, name_mapping, 
            n_clusters, label_dict, 
            save_excel=False # <--- Don't save individual runs
        )
        
        # Filter out non-numeric for averaging
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)

    # ------------------------------------------------------------------ #
    # Calculate Mean & Save
    # ------------------------------------------------------------------ #
    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        mean_metrics = df_all.mean().to_dict()
        
        print("\n=== Aggregated Results ===")
        print(df_all.mean())

        # Save ONLY the mean to Excel
        # We assume splitting keys into Cluster/Classif/Mono based on naming convention
        
        # 1. Clustering
        clus_keys = ['silhouette', 'cramers', 'spearman', 'n_k']
        clus_res = {k: v for k, v in mean_metrics.items() if any(x in k for x in clus_keys) and 'rf' not in k and 'svm' not in k}
        _append_to_excel(os.path.join(results_dir, 'clustering_results.xlsx'), f"{method_name} Mean", clus_res)
        
        # 2. Classification
        class_res = {k: v for k, v in mean_metrics.items() if 'rf_' in k or 'svm_' in k}
        _append_to_excel(os.path.join(results_dir, 'classification_results.xlsx'), f"{method_name} Mean", class_res)
        
        # 3. Monotonic
        mono_res = {k: v for k, v in mean_metrics.items() if 'corr' in k or 'mean' in k}
        _append_to_excel(os.path.join(results_dir, 'monotonic_results.xlsx'), f"{method_name} Mean", mono_res)
        
        print("\nMean results saved to Excel.")
        return df_all.mean()
    
import os
import glob
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, silhouette_score, confusion_matrix
from scipy.stats import spearmanr

# Helper function to align clusters using Hungarian Algorithm
def align_clusters(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    # linear_sum_assignment finds min cost, subtract from max to find max overlap
    row_ind, col_ind = linear_sum_assignment(cm.max() - cm)
    mapping = {col: row for row, col in zip(row_ind, col_ind)}
    return mapping

# Helper function to calculate Spearman correlation for clustering
def get_spearman(tr_preds, tr_vals):
    if tr_vals is None or len(tr_vals) == 0: 
        return None
    try:
        mask = ~np.isnan(tr_vals)
        tr_vals = tr_vals[mask]
        tr_preds = tr_preds[mask]
        df_tr = pd.DataFrame({'c': tr_preds, 'v': tr_vals})
        means = df_tr.groupby('c')['v'].mean().sort_values()
        rank_map = {c: i for i, c in enumerate(means.index)}
        ranked_preds = df_tr['c'].map(rank_map)
        rho_tr, _ = spearmanr(ranked_preds, df_tr['v'])
        return rho_tr
    except:
        return None
    




import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from scipy.stats import spearmanr, pearsonr

def compute_trial_regression_metrics(merged_df, train_idx, test_idx, train_preds, test_preds, trial_col, target_col, prefix=""):
    """
    Aggregates window-level continuous predictions into trial-level predictions
    and computes Regression/Correlation metrics.
    """
    df = merged_df.copy()
    
    # 1. Map indices to the merged dataframe
    merged_train_mask = np.isin(train_idx, df.index)
    merged_test_mask  = np.isin(test_idx,  df.index)
    
    # 2. Initialize prediction array with NaN
    all_preds = np.full(len(df), np.nan, dtype=float)
    
    # 3. Find exact positions
    train_pos = np.where(np.isin(df.index, train_idx))[0]
    test_pos  = np.where(np.isin(df.index, test_idx))[0]
    
    # 4. Inject the continuous predictions
    all_preds[train_pos] = train_preds[merged_train_mask]
    all_preds[test_pos]  = test_preds[merged_test_mask]
    
    # 5. Add tracking columns
    df['pred_score'] = all_preds
    df['split'] = 'none'
    df.loc[train_pos, 'split'] = 'train'
    df.loc[test_pos, 'split'] = 'test'
    
    # 6. Filter out unused rows
    valid_df = df.dropna(subset=['pred_score', target_col]).copy()
    
    if trial_col not in valid_df.columns:
        trial_col = 'Label' # Fallback if no trial info exists
        
    # ==========================================
    # FINAL TRIAL AGGREGATION
    # ==========================================
    final_agg_df = valid_df.groupby(['par', trial_col, 'split']).agg(
        trial_pred_score=('pred_score', 'mean'), 
        trial_true_score=(target_col, 'first')
    ).reset_index()
    
    # Optional: If discrete true labels exist, grab them for clustering/classification tracking
    if 'Label' in valid_df.columns:
        final_agg_df = final_agg_df.merge(
            valid_df.groupby(['par', trial_col, 'split']).agg(true_label=('Label', 'first')).reset_index(),
            on=['par', trial_col, 'split']
        )
    
    # ==========================================
    # METRICS CALCULATION
    # ==========================================
    results = {}
    
    # Train Metrics
    train_trials = final_agg_df[final_agg_df['split'] == 'train'].dropna(subset=['trial_pred_score', 'trial_true_score'])
    if len(train_trials) > 1:
        results[f"{prefix}trial_mae_train"] = mean_absolute_error(train_trials['trial_true_score'], train_trials['trial_pred_score'])
        results[f"{prefix}trial_spearman_train"] = spearmanr(train_trials['trial_pred_score'], train_trials['trial_true_score'])[0]
        results[f"{prefix}trial_pearson_train"] = pearsonr(train_trials['trial_pred_score'], train_trials['trial_true_score'])[0]
            
    # Test Metrics
    test_trials = final_agg_df[final_agg_df['split'] == 'test'].dropna(subset=['trial_pred_score', 'trial_true_score'])
    if len(test_trials) > 1:
        results[f"{prefix}trial_mae_test"] = mean_absolute_error(test_trials['trial_true_score'], test_trials['trial_pred_score'])
        results[f"{prefix}trial_spearman_test"] = spearmanr(test_trials['trial_pred_score'], test_trials['trial_true_score'])[0]
        results[f"{prefix}trial_pearson_test"] = pearsonr(test_trials['trial_pred_score'], test_trials['trial_true_score'])[0]
            
    return results, test_trials

def evaluate_rnc_representations(
    method_name, save_folder, outputs1, outputs2, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    save_excel=True, trial_col='Trial'
):
    os.makedirs(save_folder, exist_ok=True)
    rnc_results = {}

    # ------------------------------------------------------------------ #
    # Unpack outputs 
    # ------------------------------------------------------------------ #
    y_train, train_indices, y_test, test_indices = outputs1
    
    # Flexible unpacking for outputs2
    labels_f, persons_f, trials_f, loaded_osats_f = None, None, None, None
    if len(outputs2) >= 2:
        labels_f, persons_f = outputs2[0], outputs2[1]
    if len(outputs2) >= 3:
        trials_f = outputs2[2]
    if len(outputs2) >= 4:
        loaded_osats_f = outputs2[3]

    if trials_f is None or len(trials_f) == 0:
        trials_f = np.zeros(len(persons_f))
        trial_col = 'Label'

    # ------------------------------------------------------------------ #
    # Build Full DataFrames & Sync with comp_file
    # ------------------------------------------------------------------ #
    y_train_df = pd.DataFrame(y_train, index=train_indices)
    y_test_df  = pd.DataFrame(y_test, index=test_indices)
    y_full = pd.concat([y_train_df, y_test_df]).sort_index().values
    
    temp_dict = {
        'par': persons_f,
        trial_col: trials_f,
        'y_vec': list(y_full)
    }
    if labels_f is not None:
        temp_dict['Label'] = labels_f
    if loaded_osats_f is not None:
        temp_dict['loaded_osats'] = loaded_osats_f

    temp_df = pd.DataFrame(temp_dict)
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

    # Participant mapping for comp_file
    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    # Merge
    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
    if trial_col != 'Label' and 'Label' in temp_df.columns and 'Label' in comp_file.columns:
        temp_df_merge = temp_df.drop(columns=['Label'])
    else:
        temp_df_merge = temp_df
        
    merged = temp_df_merge.merge(comp_file, on=['par', trial_col], how='left')

    # Re-attach Label if it was dropped for the merge
    if 'Label' not in merged.columns and labels_f is not None:
        merged['Label'] = labels_f

    # Determine Target Column
    target_col = comp_cols[0]
    
    # If the target column is missing from the merge but loaded_osats was provided, fallback to it
    if target_col not in merged.columns:
        if loaded_osats_f is not None:
            merged[target_col] = loaded_osats_f
        else:
            raise ValueError(f"Target column '{target_col}' not found in comp_file and no fallback provided in npz.")

    # ------------------------------------------------------------------ #
    # LINEAR PROBING: SSL Feature -> Continuous Variable
    # ------------------------------------------------------------------ #
    # Extract aligned, non-NaN training data to fit the regressor
    train_data = merged.iloc[train_indices].dropna(subset=[target_col])
    test_data = merged.iloc[test_indices].dropna(subset=[target_col])

    if train_data.empty or test_data.empty:
        print(f"[Warning] Insufficient non-NaN targets for {method_name}. Skipping regression.")
        return {}, pd.DataFrame()

    y_train_fit = np.stack(train_data['y_vec'].values)
    target_train_fit = train_data[target_col].values

    y_test_fit = np.stack(test_data['y_vec'].values)
    target_test_fit = test_data[target_col].values

    # Fit Ridge (Linear Probe)
    regressor = RidgeCV(alphas=(1, 10, 100,1000))
    regressor.fit(y_train_fit, target_train_fit)
    
    # Predict on ALL windows (even those with NaN targets, to maintain index alignment)
    y_train_all = np.stack(merged.iloc[train_indices]['y_vec'].values)
    y_test_all = np.stack(merged.iloc[test_indices]['y_vec'].values)
    
    train_score_preds_all = regressor.predict(y_train_all)
    test_score_preds_all = regressor.predict(y_test_all)

    # Window-Level Regression Metrics (Evaluated only on valid non-NaN fit subset)
    train_fit_preds = regressor.predict(y_train_fit)
    test_fit_preds = regressor.predict(y_test_fit)

    if len(train_fit_preds) > 1:
        rnc_results["win_mae_train"] = mean_absolute_error(target_train_fit, train_fit_preds)
        rnc_results["win_spearman_train"] = spearmanr(target_train_fit, train_fit_preds)[0]
        rnc_results["win_pearson_train"] = pearsonr(target_train_fit, train_fit_preds)[0]

    if len(test_fit_preds) > 1:
        rnc_results["win_mae_test"] = mean_absolute_error(target_test_fit, test_fit_preds)
        rnc_results["win_spearman_test"] = spearmanr(target_test_fit, test_fit_preds)[0]
        rnc_results["win_pearson_test"] = pearsonr(target_test_fit, test_fit_preds)[0]

    # ------------------------------------------------------------------ #
    # Trial-Level Aggregation Metrics
    # ------------------------------------------------------------------ #
    trial_metrics_raw, test_trials = compute_trial_regression_metrics(
        merged, train_indices, test_indices, 
        train_score_preds_all, test_score_preds_all, trial_col, target_col, prefix=""
    )
    rnc_results.update(trial_metrics_raw)

    # ------------------------------------------------------------------ #
    # DISCRETE CLASSIFICATION (Optional)
    # ------------------------------------------------------------------ #
    classification_results = {}
    if labels_f is not None:
        train_labels, test_labels = labels_f[train_indices], labels_f[test_indices]
        
        rf = RandomForestClassifier(random_state=42)
        rf.fit(y_train, train_labels)
        rf_train_preds = rf.predict(y_train)
        rf_test_preds = rf.predict(y_test)
        
        classification_results['rf_acc_train'] = accuracy_score(train_labels, rf_train_preds)
        classification_results['rf_f1_train'] = f1_score(train_labels, rf_train_preds, average='macro')
        classification_results['rf_acc_test'] = accuracy_score(test_labels, rf_test_preds)
        classification_results['rf_f1_test'] = f1_score(test_labels, rf_test_preds, average='macro')

        svm = SVC(random_state=42)
        svm.fit(y_train, train_labels)
        svm_train_preds = svm.predict(y_train)
        svm_test_preds = svm.predict(y_test)
        
        classification_results['svm_acc_train'] = accuracy_score(train_labels, svm_train_preds)
        classification_results['svm_f1_train'] = f1_score(train_labels, svm_train_preds, average='macro')
        classification_results['svm_acc_test'] = accuracy_score(test_labels, svm_test_preds)
        classification_results['svm_f1_test'] = f1_score(test_labels, svm_test_preds, average='macro')

    # ------------------------------------------------------------------ #
    # VISUALIZATION: PCA Colored by Continuous Score
    # ------------------------------------------------------------------ #
    if y_test_fit.shape[1] >= 2 and len(test_fit_preds) > 0:
        n_comp = min(3, y_test_fit.shape[1])
        pca_viz = PCA(n_components=n_comp, random_state=42)
        y_test_pca = pca_viz.fit_transform(y_test_fit)
        
        fig_pca = go.Figure()
        
        if n_comp == 3:
            fig_pca.add_trace(go.Scatter3d(
                x=y_test_pca[:, 0], y=y_test_pca[:, 1], z=y_test_pca[:, 2],
                mode='markers',
                marker=dict(
                    size=6, 
                    color=test_fit_preds,
                    colorscale='Viridis', 
                    colorbar=dict(title=f"Predicted {target_col}"),
                    opacity=0.8, line=dict(color='black', width=0.5)
                ),
                text=[f"True {target_col}: {t:.2f}<br>Pred {target_col}: {p:.2f}" for t, p in zip(target_test_fit, test_fit_preds)],
                showlegend=False
            ))
            fig_pca.update_layout(title=f'Test Set PCA (Colored by Pred {target_col})', scene=dict(xaxis_title='PC 1', yaxis_title='PC 2', zaxis_title='PC 3'))
        else:
            fig_pca.add_trace(go.Scatter(
                x=y_test_pca[:, 0], y=y_test_pca[:, 1],
                mode='markers',
                marker=dict(size=8, color=test_fit_preds, colorscale='Viridis', showscale=True),
                text=[f"True: {t:.2f} Pred: {p:.2f}" for t, p in zip(target_test_fit, test_fit_preds)]
            ))
            fig_pca.update_layout(title=f'Test Set PCA 2D (Colored by Pred {target_col})')
            
        fig_pca.write_html(os.path.join(save_folder, 'test_pca_continuous.html'))

    # ------------------------------------------------------------------ #
    # SAVE TO EXCEL
    # ------------------------------------------------------------------ #
    if save_excel:
        reg_file = os.path.join(results_dir, 'rnc_regression_results.xlsx')
        _append_to_excel(reg_file, method_name, rnc_results)

        if labels_f is not None:
            class_file = os.path.join(results_dir, 'classification_results.xlsx')
            _append_to_excel(class_file, method_name, classification_results)

    combined_results = {**rnc_results, **classification_results}
    return combined_results, test_trials

def _append_to_excel(file_path, method_name, results_dict):
    exists = os.path.exists(file_path)
    if exists:
        with pd.ExcelFile(file_path) as xls:
            df = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df['method'] == method_name) | df['method'].str.startswith(method_name + ' run')
        run_count = len(df[matching]) + 1
    else:
        df = pd.DataFrame()
        run_count = 1

    final_method = f"{method_name} run{run_count}" if run_count > 1 else method_name
    new_row = pd.DataFrame([{'method': final_method, **results_dict}])
    
    df = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a': writer_kwargs['if_sheet_exists'] = 'replace'
    
    with pd.ExcelWriter(file_path, **writer_kwargs) as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)

def evaluate_rnc_multi_runs(
    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    trial_col='Trial'
):
    print(f"Starting Multi-Run Regression Evaluation for: {method_name}")
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    # Check for any .npz files (supports both old clustering and new RNC naming conventions)
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs_run*.npz')))
    if not run_files:
        run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs*.npz')))
        
    if not run_files:
        print("No output files found.")
        return

    all_metrics = []
    all_trials = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        # 1. Safely extract Features and Indices
        if 'post_train_feats' in keys:
            y_train = loaded_data['post_train_feats']
            i_train = loaded_data['post_train_idx']
            y_test = loaded_data['post_test_feats']
            i_test = loaded_data['post_test_idx']
        elif 'y_train_kmeans' in keys:
            y_train = loaded_data['y_train_kmeans']
            i_train = loaded_data['train_indices']
            y_test = loaded_data['y_test_kmeans']
            i_test = loaded_data['test_indices']
        else:
            print(f"Skipping {npz_path}: Unknown format.")
            continue
            
        outputs1 = (y_train, i_train, y_test, i_test)
        
        # 2. Safely extract Meta-Data (Labels, Persons, Trials, Target Scores)
        labels = loaded_data['labels'] if 'labels' in keys else None
        persons = loaded_data['persons'] if 'persons' in keys else None
        trials = loaded_data['trials'] if 'trials' in keys else None
        osats = loaded_data['osats'] if 'osats' in keys else None

        outputs2 = (labels, persons, trials, osats)

        run_save_folder = os.path.join(SAVE_DIR_BASE, f"plots_run{i}")
        
        metrics, test_trials = evaluate_rnc_representations(
            method_name, run_save_folder, outputs1, outputs2, 
            comp_file, comp_cols, results_dir, name_mapping, 
            label_dict, save_excel=False, trial_col=trial_col
        )
        
        if not metrics:
            continue
            
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)
        all_trials.append(test_trials)

    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        mean_metrics = df_all.mean().to_dict()
        
        print("\n=== Aggregated Results ===")
        print(df_all.mean())

        
        
        # Save Classification Metrics
        class_res = {k: v for k, v in mean_metrics.items() if 'rf_' in k or 'svm_' in k}
        if class_res:
            _append_to_excel(os.path.join(results_dir, 'classification_results.xlsx'), f"{method_name} Mean", class_res)
        
        # Overall Spearman correlation across ALL aggregated test trials
        if all_trials:
            tr_all = pd.concat(all_trials)
            if len(tr_all) > 1:
                rho_test, _ = spearmanr(tr_all['trial_pred_score'], tr_all['trial_true_score'])
                mean_metrics[f"overall_spearman_test"] = rho_test
                print(f"Overall Test Spearman: {rho_test:.4f}")
        # Save Regression Metrics
        reg_keys = ['mae', 'spearman', 'pearson',"overall_spearman_test"]
        reg_res = {k: v for k, v in mean_metrics.items() if any(x in k for x in reg_keys)}
        _append_to_excel(os.path.join(results_dir, 'rnc_regression_results.xlsx'), f"{method_name} Mean", reg_res)

        print("\nMean results saved to Excel.")
        return mean_metrics


import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr, pearsonr

def compute_multitarget_trial_metrics(merged_df, train_idx, test_idx, train_preds_dict, test_preds_dict, trial_col, comp_cols, prefix=""):
    """
    Aggregates window-level continuous predictions into trial-level predictions
    for MULTIPLE target columns and computes Regression/Correlation metrics.
    """
    df = merged_df.copy()
    
    merged_train_mask = np.isin(train_idx, df.index)
    merged_test_mask  = np.isin(test_idx,  df.index)
    
    train_pos = np.where(np.isin(df.index, train_idx))[0]
    test_pos  = np.where(np.isin(df.index, test_idx))[0]
    
    df['split'] = 'none'
    df.loc[train_pos, 'split'] = 'train'
    df.loc[test_pos, 'split'] = 'test'
    
    # Inject predictions for each target column
    for target in comp_cols:
        if target not in train_preds_dict:
            continue
        
        all_preds = np.full(len(df), np.nan, dtype=float)
        all_preds[train_pos] = train_preds_dict[target][merged_train_mask]
        all_preds[test_pos]  = test_preds_dict[target][merged_test_mask]
        df[f'pred_{target}'] = all_preds
    
    if trial_col not in df.columns:
        trial_col = 'Label'
        
    # ==========================================
    # FINAL TRIAL AGGREGATION
    # ==========================================
    agg_dict = {}
    for target in comp_cols:
        if f'pred_{target}' in df.columns and target in df.columns:
            agg_dict[f'pred_{target}'] = 'mean'
            agg_dict[target] = 'first'
            
    final_agg_df = df.groupby(['par', trial_col, 'split']).agg(agg_dict).reset_index()
    
    # Rename target columns to 'true_{target}' for downstream metric calculations
    rename_dict = {target: f'true_{target}' for target in comp_cols if target in final_agg_df.columns}
    final_agg_df.rename(columns=rename_dict, inplace=True)
    
    # ==========================================
    # METRICS CALCULATION
    # ==========================================
    results = {}
    
    train_trials = final_agg_df[final_agg_df['split'] == 'train']
    test_trials = final_agg_df[final_agg_df['split'] == 'test']
    
    for target in comp_cols:
        if f'pred_{target}' not in final_agg_df.columns:
            continue
            
        # Train Metrics per target
        tr_valid = train_trials.dropna(subset=[f'pred_{target}', f'true_{target}'])
        if len(tr_valid) > 1:
            results[f"{prefix}{target}_trial_mae_train"] = mean_absolute_error(tr_valid[f'true_{target}'], tr_valid[f'pred_{target}'])
            results[f"{prefix}{target}_trial_spearman_train"] = spearmanr(tr_valid[f'pred_{target}'], tr_valid[f'true_{target}'])[0]
            results[f"{prefix}{target}_trial_pearson_train"] = pearsonr(tr_valid[f'pred_{target}'], tr_valid[f'true_{target}'])[0]
            
        # Test Metrics per target
        ts_valid = test_trials.dropna(subset=[f'pred_{target}', f'true_{target}'])
        if len(ts_valid) > 1:
            results[f"{prefix}{target}_trial_mae_test"] = mean_absolute_error(ts_valid[f'true_{target}'], ts_valid[f'pred_{target}'])
            results[f"{prefix}{target}_trial_spearman_test"] = spearmanr(ts_valid[f'pred_{target}'], ts_valid[f'true_{target}'])[0]
            results[f"{prefix}{target}_trial_pearson_test"] = pearsonr(ts_valid[f'pred_{target}'], ts_valid[f'true_{target}'])[0]

    # Calculate Means across all targets
    for metric_type in ['trial_mae_train', 'trial_spearman_train', 'trial_pearson_train', 'trial_mae_test', 'trial_spearman_test', 'trial_pearson_test']:
        metric_vals = [results[k] for k in results if metric_type in k and 'mean_' not in k]
        if metric_vals:
            results[f"{prefix}mean_{metric_type}"] = np.mean(metric_vals)
            
    return results, final_agg_df

def evaluate_multitarget_rnc_representations(
    method_name, save_folder, outputs1, outputs2, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    save_excel=True, trial_col='Trial'
):
    os.makedirs(save_folder, exist_ok=True)
    rnc_results = {}

    # Unpack outputs 
    y_train, train_indices, y_test, test_indices = outputs1
    
    labels_f, persons_f, trials_f, loaded_osats_f = None, None, None, None
    if len(outputs2) >= 2:
        labels_f, persons_f = outputs2[0], outputs2[1]
    if len(outputs2) >= 3:
        trials_f = outputs2[2]
    if len(outputs2) >= 4:
        loaded_osats_f = outputs2[3]

    if trials_f is None or len(trials_f) == 0:
        trials_f = np.zeros(len(persons_f))
        trial_col = 'Label'

    # Build Full DataFrames & Sync with comp_file
    y_train_df = pd.DataFrame(y_train, index=train_indices)
    y_test_df  = pd.DataFrame(y_test, index=test_indices)
    y_full = pd.concat([y_train_df, y_test_df]).sort_index().values
    
    temp_dict = {
        'par': persons_f,
        trial_col: trials_f,
        'y_vec': list(y_full)
    }
    if labels_f is not None:
        temp_dict['Label'] = labels_f
    if loaded_osats_f is not None:
        # If npz has a fallback target, store it temporarily
        temp_dict['npz_fallback_target'] = loaded_osats_f

    temp_df = pd.DataFrame(temp_dict)
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
    if trial_col != 'Label' and 'Label' in temp_df.columns and 'Label' in comp_file.columns:
        temp_df_merge = temp_df.drop(columns=['Label'])
    else:
        temp_df_merge = temp_df
        
    merged = temp_df_merge.merge(comp_file, on=['par', trial_col], how='left')

    if 'Label' not in merged.columns and labels_f is not None:
        merged['Label'] = labels_f

    # ------------------------------------------------------------------ #
    # MULTI-TARGET LINEAR PROBING
    # ------------------------------------------------------------------ #
    train_preds_dict = {}
    test_preds_dict = {}
    
    y_train_all = np.stack(merged.iloc[train_indices]['y_vec'].values)
    y_test_all = np.stack(merged.iloc[test_indices]['y_vec'].values)

    for target_col in comp_cols:
        actual_target_col = target_col
        
        if target_col not in merged.columns:
            if 'npz_fallback_target' in merged.columns and target_col == comp_cols[0]:
                actual_target_col = 'npz_fallback_target'
            else:
                print(f"[Warning] Target '{target_col}' not found. Skipping.")
                continue

        train_data = merged.iloc[train_indices].dropna(subset=[actual_target_col])
        if train_data.empty:
            continue

        y_train_fit = np.stack(train_data['y_vec'].values)
        target_train_fit = train_data[actual_target_col].values

        # Fit independent Ridge (Linear Probe) for this specific target
        regressor = Ridge(alpha=1.0)
        regressor.fit(y_train_fit, target_train_fit)
        
        # Predict on ALL windows to maintain index alignment
        train_preds_dict[target_col] = regressor.predict(y_train_all)
        test_preds_dict[target_col] = regressor.predict(y_test_all)

        # Optional: PCA Visualization strictly for the first target to avoid clutter
        if target_col == comp_cols[0] and y_test_all.shape[1] >= 2:
            n_comp = min(3, y_test_all.shape[1])
            pca_viz = PCA(n_components=n_comp, random_state=42)
            y_test_pca = pca_viz.fit_transform(y_test_all)
            
            fig_pca = go.Figure()
            if n_comp == 3:
                fig_pca.add_trace(go.Scatter3d(
                    x=y_test_pca[:, 0], y=y_test_pca[:, 1], z=y_test_pca[:, 2],
                    mode='markers',
                    marker=dict(size=6, color=test_preds_dict[target_col], colorscale='Viridis', colorbar=dict(title=f"Pred {target_col}"), opacity=0.8),
                    showlegend=False
                ))
                fig_pca.update_layout(title=f'Test Set PCA (Colored by Pred {target_col})')
            fig_pca.write_html(os.path.join(save_folder, f'test_pca_{target_col}.html'))

    # ------------------------------------------------------------------ #
    # Trial-Level Aggregation Metrics
    # ------------------------------------------------------------------ #
    trial_metrics, test_trials = compute_multitarget_trial_metrics(
        merged, train_indices, test_indices, 
        train_preds_dict, test_preds_dict, trial_col, comp_cols, prefix=""
    )
    rnc_results.update(trial_metrics)

    # ------------------------------------------------------------------ #
    # SAVE TO EXCEL
    # ------------------------------------------------------------------ #
    if save_excel:
        reg_file = os.path.join(results_dir, 'rnc_multitarget_regression_results.xlsx')
        _append_to_excel(reg_file, method_name, rnc_results)

    return rnc_results, test_trials

def _append_to_excel(file_path, method_name, results_dict):
    exists = os.path.exists(file_path)
    if exists:
        with pd.ExcelFile(file_path) as xls:
            df = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df['method'] == method_name) | df['method'].str.startswith(method_name + ' run')
        run_count = len(df[matching]) + 1
    else:
        df = pd.DataFrame()
        run_count = 1

    final_method = f"{method_name} run{run_count}" if run_count > 1 else method_name
    new_row = pd.DataFrame([{'method': final_method, **results_dict}])
    
    df = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a': writer_kwargs['if_sheet_exists'] = 'replace'
    
    with pd.ExcelWriter(file_path, **writer_kwargs) as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)

def evaluate_multitarget_rnc_multi_runs(
    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    trial_col='Trial'
):
    print(f"Starting Multi-Target Regression Evaluation for: {method_name}")
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs_run*.npz')))
    if not run_files:
        run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs*.npz')))
        
    if not run_files:
        print("No output files found.")
        return

    all_metrics = []
    all_trials = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        if 'post_train_feats' in keys:
            y_train = loaded_data['post_train_feats']
            i_train = loaded_data['post_train_idx']
            y_test = loaded_data['post_test_feats']
            i_test = loaded_data['post_test_idx']
        elif 'y_train_kmeans' in keys:
            y_train = loaded_data['y_train_kmeans']
            i_train = loaded_data['train_indices']
            y_test = loaded_data['y_test_kmeans']
            i_test = loaded_data['test_indices']
        else:
            continue
            
        outputs1 = (y_train, i_train, y_test, i_test)
        
        labels = loaded_data['labels'] if 'labels' in keys else None
        persons = loaded_data['persons'] if 'persons' in keys else None
        trials = loaded_data['trials'] if 'trials' in keys else None
        osats = loaded_data['osats'] if 'osats' in keys else None

        outputs2 = (labels, persons, trials, osats)
        run_save_folder = os.path.join(SAVE_DIR_BASE, f"plots_run{i}")
        
        metrics, test_trials = evaluate_multitarget_rnc_representations(
            method_name, run_save_folder, outputs1, outputs2, 
            comp_file, comp_cols, results_dir, name_mapping, 
            label_dict, save_excel=False, trial_col=trial_col
        )
        
        if not metrics:
            continue
            
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)
        all_trials.append(test_trials)

    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        mean_metrics = df_all.mean().to_dict()
        
        print("\n=== Aggregated Results ===")
        print(df_all.mean())
        
        # Calculate Overall Test Spearman for EACH target across all runs
        if all_trials:
            tr_all = pd.concat(all_trials)
            overall_spearmans = []
            
            for target in comp_cols:
                if f'pred_{target}' in tr_all.columns and f'true_{target}' in tr_all.columns:
                    tr_valid = tr_all.dropna(subset=[f'pred_{target}', f'true_{target}'])
                    if len(tr_valid) > 1:
                        rho_test, _ = spearmanr(tr_valid[f'pred_{target}'], tr_valid[f'true_{target}'])
                        mean_metrics[f"{target}_overall_spearman_test"] = rho_test
                        overall_spearmans.append(rho_test)
                        print(f"Overall Test Spearman [{target}]: {rho_test:.4f}")
            
            # Calculate the mean of the overall spearmans
            if overall_spearmans:
                mean_metrics["mean_overall_spearman_test"] = np.mean(overall_spearmans)

        # Save Regression Metrics to the new file name
        _append_to_excel(os.path.join(results_dir, 'rnc_multitarget_regression_results.xlsx'), f"{method_name} Mean", mean_metrics)

        print("\nMulti-Target Mean results saved to Excel.")
        return mean_metrics
    

import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import Ridge, Lasso
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr, pearsonr

def compute_summed_trial_metrics(merged_df, train_idx, test_idx, train_preds_dict, test_preds_dict, trial_col, comp_cols, prefix=""):
    """
    Aggregates window-level predictions for multiple targets, SUMS them, 
    and computes a single Spearman/Pearson/MAE on the total score.
    """
    df = merged_df.copy()
    
    merged_train_mask = np.isin(train_idx, df.index)
    merged_test_mask  = np.isin(test_idx,  df.index)
    
    train_pos = np.where(np.isin(df.index, train_idx))[0]
    test_pos  = np.where(np.isin(df.index, test_idx))[0]
    
    df['split'] = 'none'
    df.loc[train_pos, 'split'] = 'train'
    df.loc[test_pos, 'split'] = 'test'
    
    # Inject predictions for each target column
    for target in comp_cols:
        if target not in train_preds_dict:
            continue
        
        all_preds = np.full(len(df), np.nan, dtype=float)
        all_preds[train_pos] = train_preds_dict[target][merged_train_mask]
        all_preds[test_pos]  = test_preds_dict[target][merged_test_mask]
        df[f'pred_{target}'] = all_preds
    
    if trial_col not in df.columns:
        trial_col = 'Label'
        
    # ==========================================
    # FINAL TRIAL AGGREGATION
    # ==========================================
    agg_dict = {}
    valid_targets = [t for t in comp_cols if f'pred_{t}' in df.columns and t in df.columns]
    
    for target in valid_targets:
        agg_dict[f'pred_{target}'] = 'mean'
        agg_dict[target] = 'first'
            
    final_agg_df = df.groupby(['par', trial_col, 'split']).agg(agg_dict).reset_index()
    
    # Calculate Summed Totals
    pred_cols = [f'pred_{t}' for t in valid_targets]
    true_cols = valid_targets
    
    # Sum across the rows for both predictions and true scores
    final_agg_df['trial_pred_total'] = final_agg_df[pred_cols].sum(axis=1, skipna=False)
    final_agg_df['trial_true_total'] = final_agg_df[true_cols].sum(axis=1, skipna=False)
    
    # ==========================================
    # METRICS CALCULATION (On Totals Only)
    # ==========================================
    results = {}
    
    train_trials = final_agg_df[final_agg_df['split'] == 'train'].dropna(subset=['trial_pred_total', 'trial_true_total'])
    test_trials  = final_agg_df[final_agg_df['split'] == 'test'].dropna(subset=['trial_pred_total', 'trial_true_total'])
    
    # Train Metrics
    if len(train_trials) > 1:
        results[f"{prefix}total_mae_train"] = mean_absolute_error(train_trials['trial_true_total'], train_trials['trial_pred_total'])
        results[f"{prefix}total_spearman_train"] = spearmanr(train_trials['trial_pred_total'], train_trials['trial_true_total'])[0]
        results[f"{prefix}total_pearson_train"] = pearsonr(train_trials['trial_pred_total'], train_trials['trial_true_total'])[0]
        
    # Test Metrics
    if len(test_trials) > 1:
        results[f"{prefix}total_mae_test"] = mean_absolute_error(test_trials['trial_true_total'], test_trials['trial_pred_total'])
        results[f"{prefix}total_spearman_test"] = spearmanr(test_trials['trial_pred_total'], test_trials['trial_true_total'])[0]
        results[f"{prefix}total_pearson_test"] = pearsonr(test_trials['trial_pred_total'], test_trials['trial_true_total'])[0]

    return results, final_agg_df

def evaluate_summed_rnc_representations(
    method_name, save_folder, outputs1, outputs2, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    save_excel=True, trial_col='Trial', probe_type='ridge',alpha=1.0
):
    os.makedirs(save_folder, exist_ok=True)
    rnc_results = {}

    # Unpack outputs 
    y_train, train_indices, y_test, test_indices = outputs1
    
    labels_f, persons_f, trials_f, loaded_osats_f = None, None, None, None
    if len(outputs2) >= 2:
        labels_f, persons_f = outputs2[0], outputs2[1]
    if len(outputs2) >= 3:
        trials_f = outputs2[2]
    if len(outputs2) >= 4:
        loaded_osats_f = outputs2[3]

    if trials_f is None or len(trials_f) == 0:
        trials_f = np.zeros(len(persons_f))
        trial_col = 'Label'

    # Build Full DataFrames & Sync with comp_file
    y_train_df = pd.DataFrame(y_train, index=train_indices)
    y_test_df  = pd.DataFrame(y_test, index=test_indices)
    y_full = pd.concat([y_train_df, y_test_df]).sort_index().values
    
    temp_dict = {
        'par': persons_f,
        trial_col: trials_f,
        'y_vec': list(y_full)
    }
    if labels_f is not None:
        temp_dict['Label'] = labels_f

    temp_df = pd.DataFrame(temp_dict)
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
    if trial_col != 'Label' and 'Label' in temp_df.columns and 'Label' in comp_file.columns:
        temp_df_merge = temp_df.drop(columns=['Label'])
    else:
        temp_df_merge = temp_df
        
    merged = temp_df_merge.merge(comp_file, on=['par', trial_col], how='left')

    if 'Label' not in merged.columns and labels_f is not None:
        merged['Label'] = labels_f

    # ------------------------------------------------------------------ #
    # MULTI-TARGET LINEAR PROBING
    # ------------------------------------------------------------------ #
    train_preds_dict = {}
    test_preds_dict = {}
    
    y_train_all = np.stack(merged.iloc[train_indices]['y_vec'].values)
    y_test_all = np.stack(merged.iloc[test_indices]['y_vec'].values)

    for target_col in comp_cols:
        if target_col not in merged.columns:
            print(f"[Warning] Target '{target_col}' not found. Skipping.")
            continue

        train_data = merged.iloc[train_indices].dropna(subset=[target_col])
        if train_data.empty:
            continue

        y_train_fit = np.stack(train_data['y_vec'].values)
        target_train_fit = train_data[target_col].values

        # Select Probe Type
        if probe_type.lower() == 'lasso':
            regressor = Lasso(alpha=alpha)
        else:
            regressor = Ridge(alpha=alpha)
            
        regressor.fit(y_train_fit, target_train_fit)
        
        # Predict on ALL windows
        train_preds_dict[target_col] = regressor.predict(y_train_all)
        test_preds_dict[target_col] = regressor.predict(y_test_all)

    # ------------------------------------------------------------------ #
    # Trial-Level Aggregation Metrics
    # ------------------------------------------------------------------ #
    trial_metrics, test_trials = compute_summed_trial_metrics(
        merged, train_indices, test_indices, 
        train_preds_dict, test_preds_dict, trial_col, comp_cols, prefix=""
    )
    rnc_results.update(trial_metrics)

    # ------------------------------------------------------------------ #
    # SAVE TO EXCEL
    # ------------------------------------------------------------------ #
    if save_excel:
        reg_file = os.path.join(results_dir, 'rnc_summed_regression_results.xlsx')
        _append_to_excel(reg_file, method_name, rnc_results)

    return rnc_results, test_trials

def _append_to_excel(file_path, method_name, results_dict):
    exists = os.path.exists(file_path)
    if exists:
        with pd.ExcelFile(file_path) as xls:
            df = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df['method'] == method_name) | df['method'].str.startswith(method_name + ' run')
        run_count = len(df[matching]) + 1
    else:
        df = pd.DataFrame()
        run_count = 1

    final_method = f"{method_name} run{run_count}" if run_count > 1 else method_name
    new_row = pd.DataFrame([{'method': final_method, **results_dict}])
    
    df = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a': writer_kwargs['if_sheet_exists'] = 'replace'
    
    with pd.ExcelWriter(file_path, **writer_kwargs) as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)

def evaluate_summed_rnc_multi_runs(
    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    trial_col='Trial', probe_type='ridge',alpha=1.0
):
    print(f"Starting Summed-Target Regression Evaluation for: {method_name} using {probe_type.upper()}")
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs_run*.npz')))
    if not run_files:
        run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs*.npz')))
        
    if not run_files:
        print("No output files found.")
        return

    all_metrics = []
    all_trials = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        if 'post_train_feats' in keys:
            y_train = loaded_data['post_train_feats']
            i_train = loaded_data['post_train_idx']
            y_test = loaded_data['post_test_feats']
            i_test = loaded_data['post_test_idx']
        elif 'y_train_kmeans' in keys:
            y_train = loaded_data['y_train_kmeans']
            i_train = loaded_data['train_indices']
            y_test = loaded_data['y_test_kmeans']
            i_test = loaded_data['test_indices']
        else:
            continue
            
        outputs1 = (y_train, i_train, y_test, i_test)
        
        labels = loaded_data['labels'] if 'labels' in keys else None
        persons = loaded_data['persons'] if 'persons' in keys else None
        trials = loaded_data['trials'] if 'trials' in keys else None
        osats = loaded_data['osats'] if 'osats' in keys else None

        outputs2 = (labels, persons, trials, osats)
        run_save_folder = os.path.join(SAVE_DIR_BASE, f"plots_run{i}")
        
        metrics, test_trials = evaluate_summed_rnc_representations(
            method_name, run_save_folder, outputs1, outputs2, 
            comp_file, comp_cols, results_dir, name_mapping, 
            label_dict, save_excel=False, trial_col=trial_col, probe_type=probe_type, alpha=alpha
        )
        
        if not metrics:
            continue
            
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)
        all_trials.append(test_trials)

    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        mean_metrics = df_all.mean().to_dict()
        
        print("\n=== Aggregated Results ===")
        print(df_all.mean())
        
        # Calculate Overall Test Spearman on the Summed Totals across all runs
        if all_trials:
            tr_all = pd.concat(all_trials)
            if 'trial_pred_total' in tr_all.columns and 'trial_true_total' in tr_all.columns:
                tr_valid = tr_all.dropna(subset=['trial_pred_total', 'trial_true_total'])
                if len(tr_valid) > 1:
                    rho_test, _ = spearmanr(tr_valid['trial_pred_total'], tr_valid['trial_true_total'])
                    mean_metrics["overall_spearman_test_total"] = rho_test
                    print(f"Overall Summed Test Spearman: {rho_test:.4f}")

        # Save Regression Metrics to the new file name
        _append_to_excel(os.path.join(results_dir, 'rnc_summed_regression_results.xlsx'), f"{method_name} Mean", mean_metrics)

        print("\nSummed-Target Mean results saved to Excel.")
        return mean_metrics
    


import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import LinearSVR
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr, pearsonr

def compute_summed_trial_metrics(merged_df, train_idx, test_idx, train_preds_dict, test_preds_dict, trial_col, comp_cols, prefix=""):
    """
    Aggregates window-level predictions for multiple targets, SUMS them, 
    and computes a single Spearman/Pearson/MAE on the total score.
    """
    df = merged_df.copy()
    
    merged_train_mask = np.isin(train_idx, df.index)
    merged_test_mask  = np.isin(test_idx,  df.index)
    
    train_pos = np.where(np.isin(df.index, train_idx))[0]
    test_pos  = np.where(np.isin(df.index, test_idx))[0]
    
    df['split'] = 'none'
    df.loc[train_pos, 'split'] = 'train'
    df.loc[test_pos, 'split'] = 'test'
    
    # Inject predictions for each target column
    for target in comp_cols:
        if target not in train_preds_dict:
            continue
        
        all_preds = np.full(len(df), np.nan, dtype=float)
        all_preds[train_pos] = train_preds_dict[target][merged_train_mask]
        all_preds[test_pos]  = test_preds_dict[target][merged_test_mask]
        df[f'pred_{target}'] = all_preds
    
    if trial_col not in df.columns:
        trial_col = 'Label'
        
    # ==========================================
    # FINAL TRIAL AGGREGATION
    # ==========================================
    agg_dict = {}
    valid_targets = [t for t in comp_cols if f'pred_{t}' in df.columns and t in df.columns]
    
    for target in valid_targets:
        agg_dict[f'pred_{target}'] = 'mean'
        agg_dict[target] = 'first'
            
    final_agg_df = df.groupby(['par', trial_col, 'split']).agg(agg_dict).reset_index()
    
    # Calculate Summed Totals
    pred_cols = [f'pred_{t}' for t in valid_targets]
    true_cols = valid_targets
    
    # Sum across the rows for both predictions and true scores
    final_agg_df['trial_pred_total'] = final_agg_df[pred_cols].sum(axis=1, skipna=False)
    final_agg_df['trial_true_total'] = final_agg_df[true_cols].sum(axis=1, skipna=False)
    
    # ==========================================
    # METRICS CALCULATION (On Totals Only)
    # ==========================================
    results = {}
    
    train_trials = final_agg_df[final_agg_df['split'] == 'train'].dropna(subset=['trial_pred_total', 'trial_true_total'])
    test_trials  = final_agg_df[final_agg_df['split'] == 'test'].dropna(subset=['trial_pred_total', 'trial_true_total'])
    
    # Train Metrics
    if len(train_trials) > 1:
        results[f"{prefix}total_mae_train"] = mean_absolute_error(train_trials['trial_true_total'], train_trials['trial_pred_total'])
        results[f"{prefix}total_spearman_train"] = spearmanr(train_trials['trial_pred_total'], train_trials['trial_true_total'])[0]
        results[f"{prefix}total_pearson_train"] = pearsonr(train_trials['trial_pred_total'], train_trials['trial_true_total'])[0]
        
    # Test Metrics
    if len(test_trials) > 1:
        results[f"{prefix}total_mae_test"] = mean_absolute_error(test_trials['trial_true_total'], test_trials['trial_pred_total'])
        results[f"{prefix}total_spearman_test"] = spearmanr(test_trials['trial_pred_total'], test_trials['trial_true_total'])[0]
        results[f"{prefix}total_pearson_test"] = pearsonr(test_trials['trial_pred_total'], test_trials['trial_true_total'])[0]

    return results, final_agg_df

def evaluate_summed_rnc_representations(
    method_name, save_folder, outputs1, outputs2, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    save_excel=True, trial_col='Trial', probe_type='ridge'
):
    os.makedirs(save_folder, exist_ok=True)
    rnc_results = {}

    # Unpack outputs 
    y_train, train_indices, y_test, test_indices = outputs1
    
    labels_f, persons_f, trials_f, loaded_osats_f = None, None, None, None
    if len(outputs2) >= 2:
        labels_f, persons_f = outputs2[0], outputs2[1]
    if len(outputs2) >= 3:
        trials_f = outputs2[2]
    if len(outputs2) >= 4:
        loaded_osats_f = outputs2[3]

    if trials_f is None or len(trials_f) == 0:
        trials_f = np.zeros(len(persons_f))
        trial_col = 'Label'

    # Build Full DataFrames & Sync with comp_file
    y_train_df = pd.DataFrame(y_train, index=train_indices)
    y_test_df  = pd.DataFrame(y_test, index=test_indices)
    y_full = pd.concat([y_train_df, y_test_df]).sort_index().values
    
    temp_dict = {
        'par': persons_f,
        trial_col: trials_f,
        'y_vec': list(y_full)
    }
    if labels_f is not None:
        temp_dict['Label'] = labels_f

    temp_df = pd.DataFrame(temp_dict)
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
    if trial_col != 'Label' and 'Label' in temp_df.columns and 'Label' in comp_file.columns:
        temp_df_merge = temp_df.drop(columns=['Label'])
    else:
        temp_df_merge = temp_df
        
    merged = temp_df_merge.merge(comp_file, on=['par', trial_col], how='left')

    if 'Label' not in merged.columns and labels_f is not None:
        merged['Label'] = labels_f

    # ------------------------------------------------------------------ #
    # MULTI-TARGET LINEAR PROBING
    # ------------------------------------------------------------------ #
    train_preds_dict = {}
    test_preds_dict = {}
    
    y_train_all = np.stack(merged.iloc[train_indices]['y_vec'].values)
    y_test_all = np.stack(merged.iloc[test_indices]['y_vec'].values)

    for target_col in comp_cols:
        if target_col not in merged.columns:
            print(f"[Warning] Target '{target_col}' not found. Skipping.")
            continue

        train_data = merged.iloc[train_indices].dropna(subset=[target_col])
        if train_data.empty:
            continue

        y_train_fit = np.stack(train_data['y_vec'].values)
        target_train_fit = train_data[target_col].values

        # Select Probe Type
        if probe_type.lower() == 'lasso':
            regressor = Lasso(alpha=1.0)
        elif probe_type.lower() == 'svr':
            regressor = LinearSVR(max_iter=10000, random_state=42)
        else:
            regressor = Ridge(alpha=1.0)
            
        regressor.fit(y_train_fit, target_train_fit)
        
        # Predict on ALL windows
        train_preds_dict[target_col] = regressor.predict(y_train_all)
        test_preds_dict[target_col] = regressor.predict(y_test_all)

    # ------------------------------------------------------------------ #
    # Trial-Level Aggregation Metrics
    # ------------------------------------------------------------------ #
    trial_metrics, test_trials = compute_summed_trial_metrics(
        merged, train_indices, test_indices, 
        train_preds_dict, test_preds_dict, trial_col, comp_cols, prefix=""
    )
    rnc_results.update(trial_metrics)

    # ------------------------------------------------------------------ #
    # SAVE TO EXCEL
    # ------------------------------------------------------------------ #
    if save_excel:
        reg_file = os.path.join(results_dir, 'rnc_summed_regression_results.xlsx')
        _append_to_excel(reg_file, method_name, rnc_results)

    return rnc_results, test_trials

def _append_to_excel(file_path, method_name, results_dict):
    exists = os.path.exists(file_path)
    if exists:
        with pd.ExcelFile(file_path) as xls:
            df = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df['method'] == method_name) | df['method'].str.startswith(method_name + ' run')
        run_count = len(df[matching]) + 1
    else:
        df = pd.DataFrame()
        run_count = 1

    final_method = f"{method_name} run{run_count}" if run_count > 1 else method_name
    new_row = pd.DataFrame([{'method': final_method, **results_dict}])
    
    df = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a': writer_kwargs['if_sheet_exists'] = 'replace'
    
    with pd.ExcelWriter(file_path, **writer_kwargs) as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)

def evaluate_summed_rnc_multi_runs(
    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    trial_col='Trial', probe_type='ridge'
):
    print(f"Starting Summed-Target Regression Evaluation for: {method_name} using {probe_type.upper()}")
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs_run*.npz')))
    if not run_files:
        run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs*.npz')))
        
    if not run_files:
        print("No output files found.")
        return

    all_metrics = []
    all_trials = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        if 'post_train_feats' in keys:
            y_train = loaded_data['post_train_feats']
            i_train = loaded_data['post_train_idx']
            y_test = loaded_data['post_test_feats']
            i_test = loaded_data['post_test_idx']
        elif 'y_train_kmeans' in keys:
            y_train = loaded_data['y_train_kmeans']
            i_train = loaded_data['train_indices']
            y_test = loaded_data['y_test_kmeans']
            i_test = loaded_data['test_indices']
        else:
            continue
            
        outputs1 = (y_train, i_train, y_test, i_test)
        
        labels = loaded_data['labels'] if 'labels' in keys else None
        persons = loaded_data['persons'] if 'persons' in keys else None
        trials = loaded_data['trials'] if 'trials' in keys else None
        osats = loaded_data['osats'] if 'osats' in keys else None

        outputs2 = (labels, persons, trials, osats)
        run_save_folder = os.path.join(SAVE_DIR_BASE, f"plots_run{i}")
        
        metrics, test_trials = evaluate_summed_rnc_representations(
            method_name, run_save_folder, outputs1, outputs2, 
            comp_file, comp_cols, results_dir, name_mapping, 
            label_dict, save_excel=False, trial_col=trial_col, probe_type=probe_type
        )
        
        if not metrics:
            continue
            
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)
        all_trials.append(test_trials)

    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        mean_metrics = df_all.mean().to_dict()
        
        print("\n=== Aggregated Results ===")
        print(df_all.mean())
        
        # Calculate Overall Test Spearman on the Summed Totals across all runs
        if all_trials:
            tr_all = pd.concat(all_trials)
            if 'trial_pred_total' in tr_all.columns and 'trial_true_total' in tr_all.columns:
                tr_valid = tr_all.dropna(subset=['trial_pred_total', 'trial_true_total'])
                if len(tr_valid) > 1:
                    rho_test, _ = spearmanr(tr_valid['trial_pred_total'], tr_valid['trial_true_total'])
                    mean_metrics["overall_spearman_test_total"] = rho_test
                    print(f"Overall Summed Test Spearman: {rho_test:.4f}")

        # Save Regression Metrics to the new file name
        _append_to_excel(os.path.join(results_dir, 'rnc_summed_regression_results.xlsx'), f"{method_name} Mean", mean_metrics)

        print("\nSummed-Target Mean results saved to Excel.")
        return mean_metrics



import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import Ridge, Lasso, RidgeCV, ElasticNetCV
from sklearn.svm import LinearSVR
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr, pearsonr

def compute_summed_trial_metrics(merged_df, train_idx, test_idx, train_preds_dict, test_preds_dict, trial_col, comp_cols, prefix=""):
    """
    Aggregates window-level predictions for multiple targets, SUMS them, 
    and computes a single Spearman/Pearson/MAE on the total score.
    """
    df = merged_df.copy()
    
    merged_train_mask = np.isin(train_idx, df.index)
    merged_test_mask  = np.isin(test_idx,  df.index)
    
    train_pos = np.where(np.isin(df.index, train_idx))[0]
    test_pos  = np.where(np.isin(df.index, test_idx))[0]
    
    df['split'] = 'none'
    df.loc[train_pos, 'split'] = 'train'
    df.loc[test_pos, 'split'] = 'test'
    
    # Inject predictions for each target column
    for target in comp_cols:
        if target not in train_preds_dict:
            continue
        
        all_preds = np.full(len(df), np.nan, dtype=float)
        all_preds[train_pos] = train_preds_dict[target][merged_train_mask]
        all_preds[test_pos]  = test_preds_dict[target][merged_test_mask]
        df[f'pred_{target}'] = all_preds
    
    if trial_col not in df.columns:
        trial_col = 'Label'
        
    # ==========================================
    # FINAL TRIAL AGGREGATION
    # ==========================================
    agg_dict = {}
    valid_targets = [t for t in comp_cols if f'pred_{t}' in df.columns and t in df.columns]
    
    for target in valid_targets:
        agg_dict[f'pred_{target}'] = 'mean'
        agg_dict[target] = 'first'
            
    final_agg_df = df.groupby(['par', trial_col, 'split']).agg(agg_dict).reset_index()
    
    # Calculate Summed Totals
    pred_cols = [f'pred_{t}' for t in valid_targets]
    true_cols = valid_targets
    
    # Sum across the rows for both predictions and true scores
    final_agg_df['trial_pred_total'] = final_agg_df[pred_cols].sum(axis=1, skipna=False)
    final_agg_df['trial_true_total'] = final_agg_df[true_cols].sum(axis=1, skipna=False)
    
    # ==========================================
    # METRICS CALCULATION (On Totals Only)
    # ==========================================
    results = {}
    
    train_trials = final_agg_df[final_agg_df['split'] == 'train'].dropna(subset=['trial_pred_total', 'trial_true_total'])
    test_trials  = final_agg_df[final_agg_df['split'] == 'test'].dropna(subset=['trial_pred_total', 'trial_true_total'])
    
    # Train Metrics
    if len(train_trials) > 1:
        results[f"{prefix}total_mae_train"] = mean_absolute_error(train_trials['trial_true_total'], train_trials['trial_pred_total'])
        results[f"{prefix}total_spearman_train"] = spearmanr(train_trials['trial_pred_total'], train_trials['trial_true_total'])[0]
        results[f"{prefix}total_pearson_train"] = pearsonr(train_trials['trial_pred_total'], train_trials['trial_true_total'])[0]
        
    # Test Metrics
    if len(test_trials) > 1:
        results[f"{prefix}total_mae_test"] = mean_absolute_error(test_trials['trial_true_total'], test_trials['trial_pred_total'])
        results[f"{prefix}total_spearman_test"] = spearmanr(test_trials['trial_pred_total'], test_trials['trial_true_total'])[0]
        results[f"{prefix}total_pearson_test"] = pearsonr(test_trials['trial_pred_total'], test_trials['trial_true_total'])[0]

    return results, final_agg_df

def evaluate_summed_rnc_representations(
    method_name, save_folder, outputs1, outputs2, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    save_excel=True, trial_col='Trial', probe_type='ridgecv',alpha=1.0
):
    os.makedirs(save_folder, exist_ok=True)
    rnc_results = {}

    # Unpack outputs 
    y_train, train_indices, y_test, test_indices = outputs1
    
    labels_f, persons_f, trials_f, loaded_osats_f = None, None, None, None
    if len(outputs2) >= 2:
        labels_f, persons_f = outputs2[0], outputs2[1]
    if len(outputs2) >= 3:
        trials_f = outputs2[2]
    if len(outputs2) >= 4:
        loaded_osats_f = outputs2[3]

    if trials_f is None or len(trials_f) == 0:
        trials_f = np.zeros(len(persons_f))
        trial_col = 'Label'

    # Build Full DataFrames & Sync with comp_file
    y_train_df = pd.DataFrame(y_train, index=train_indices)
    y_test_df  = pd.DataFrame(y_test, index=test_indices)
    y_full = pd.concat([y_train_df, y_test_df]).sort_index().values
    
    temp_dict = {
        'par': persons_f,
        trial_col: trials_f,
        'y_vec': list(y_full)
    }
    if labels_f is not None:
        temp_dict['Label'] = labels_f

    temp_df = pd.DataFrame(temp_dict)
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
    if trial_col != 'Label' and 'Label' in temp_df.columns and 'Label' in comp_file.columns:
        temp_df_merge = temp_df.drop(columns=['Label'])
    else:
        temp_df_merge = temp_df
        
    merged = temp_df_merge.merge(comp_file, on=['par', trial_col], how='left')

    if 'Label' not in merged.columns and labels_f is not None:
        merged['Label'] = labels_f

    # ------------------------------------------------------------------ #
    # MULTI-TARGET LINEAR PROBING
    # ------------------------------------------------------------------ #
    train_preds_dict = {}
    test_preds_dict = {}
    
    y_train_all = np.stack(merged.iloc[train_indices]['y_vec'].values)
    y_test_all = np.stack(merged.iloc[test_indices]['y_vec'].values)

    for target_col in comp_cols:
        if target_col not in merged.columns:
            print(f"[Warning] Target '{target_col}' not found. Skipping.")
            continue

        train_data = merged.iloc[train_indices].dropna(subset=[target_col])
        if train_data.empty:
            continue

        y_train_fit = np.stack(train_data['y_vec'].values)
        target_train_fit = train_data[target_col].values

        # Select Probe Type
        if probe_type.lower() == 'lasso':
            regressor = Lasso(alpha=alpha)
        elif probe_type.lower() == 'svr':
            regressor = LinearSVR(max_iter=10000, random_state=42)
        elif probe_type.lower() == 'ridgecv':
            regressor = RidgeCV(alphas=(1, 10, 100,1000))
        elif probe_type.lower() == 'elasticnetcv':
            regressor = ElasticNetCV(cv=5, random_state=42)
        else:
            regressor = Ridge(alpha=alpha)
            
        regressor.fit(y_train_fit, target_train_fit)

        
        # Predict on ALL windows
        train_preds_dict[target_col] = regressor.predict(y_train_all)
        test_preds_dict[target_col] = regressor.predict(y_test_all)

    # ------------------------------------------------------------------ #
    # Trial-Level Aggregation Metrics
    # ------------------------------------------------------------------ #
    trial_metrics, test_trials = compute_summed_trial_metrics(
        merged, train_indices, test_indices, 
        train_preds_dict, test_preds_dict, trial_col, comp_cols, prefix=""
    )
    rnc_results.update(trial_metrics)

    # ------------------------------------------------------------------ #
    # SAVE TO EXCEL
    # ------------------------------------------------------------------ #
    if save_excel:
        reg_file = os.path.join(results_dir, 'rnc_summed_regression_results.xlsx')
        _append_to_excel(reg_file, method_name, rnc_results)

    return rnc_results, test_trials

def _append_to_excel(file_path, method_name, results_dict):
    exists = os.path.exists(file_path)
    if exists:
        with pd.ExcelFile(file_path) as xls:
            df = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df['method'] == method_name) | df['method'].str.startswith(method_name + ' run')
        run_count = len(df[matching]) + 1
    else:
        df = pd.DataFrame()
        run_count = 1

    final_method = f"{method_name} run{run_count}" if run_count > 1 else method_name
    new_row = pd.DataFrame([{'method': final_method, **results_dict}])
    
    df = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a': writer_kwargs['if_sheet_exists'] = 'replace'
    
    with pd.ExcelWriter(file_path, **writer_kwargs) as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)

def evaluate_summed_rnc_multi_runs(
    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    trial_col='Trial', probe_type='ridgecv',alpha=1.0
):
    print(f"Starting Summed-Target Regression Evaluation for: {method_name} using {probe_type.upper()}")
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs_run*.npz')))
    if not run_files:
        run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs*.npz')))
        
    if not run_files:
        print("No output files found.")
        return

    all_metrics = []
    all_trials = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        if 'post_train_feats' in keys:
            y_train = loaded_data['post_train_feats']
            i_train = loaded_data['post_train_idx']
            y_test = loaded_data['post_test_feats']
            i_test = loaded_data['post_test_idx']
        elif 'y_train_kmeans' in keys:
            y_train = loaded_data['y_train_kmeans']
            i_train = loaded_data['train_indices']
            y_test = loaded_data['y_test_kmeans']
            i_test = loaded_data['test_indices']
        else:
            continue
            
        outputs1 = (y_train, i_train, y_test, i_test)
        
        labels = loaded_data['labels'] if 'labels' in keys else None
        persons = loaded_data['persons'] if 'persons' in keys else None
        trials = loaded_data['trials'] if 'trials' in keys else None
        osats = loaded_data['osats'] if 'osats' in keys else None

        outputs2 = (labels, persons, trials, osats)
        run_save_folder = os.path.join(SAVE_DIR_BASE, f"plots_run{i}")
        
        metrics, test_trials = evaluate_summed_rnc_representations(
            method_name, run_save_folder, outputs1, outputs2, 
            comp_file, comp_cols, results_dir, name_mapping, 
            label_dict, save_excel=False, trial_col=trial_col, probe_type=probe_type,alpha=alpha
        )
        
        if not metrics:
            continue
            
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)
        all_trials.append(test_trials)

    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        mean_metrics = df_all.mean().to_dict()
        
        print("\n=== Aggregated Results ===")
        print(df_all.mean())
        
        # Calculate Overall Test Spearman on the Summed Totals across all runs
        if all_trials:
            tr_all = pd.concat(all_trials)
            if 'trial_pred_total' in tr_all.columns and 'trial_true_total' in tr_all.columns:
                tr_valid = tr_all.dropna(subset=['trial_pred_total', 'trial_true_total'])
                if len(tr_valid) > 1:
                    rho_test, _ = spearmanr(tr_valid['trial_pred_total'], tr_valid['trial_true_total'])
                    mean_metrics["overall_spearman_test_total"] = rho_test
                    print(f"Overall Summed Test Spearman: {rho_test:.4f}")

        # Save Regression Metrics to the new file name
        _append_to_excel(os.path.join(results_dir, 'rnc_summed_regression_results.xlsx'), f"{method_name} Mean", mean_metrics)

        print("\nSummed-Target Mean results saved to Excel.")
        return mean_metrics



import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import Ridge, Lasso, RidgeCV, ElasticNetCV
from sklearn.svm import LinearSVR
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr, pearsonr

def compute_summed_trial_metrics(merged_df, train_idx, test_idx, train_preds_dict, test_preds_dict, trial_col, comp_cols, prefix=""):
    """
    Aggregates window-level predictions for multiple targets, SUMS them, 
    and computes a single Spearman/Pearson/MAE on the total score.
    """
    df = merged_df.copy()
    
    merged_train_mask = np.isin(train_idx, df.index)
    merged_test_mask  = np.isin(test_idx,  df.index)
    
    train_pos = np.where(np.isin(df.index, train_idx))[0]
    test_pos  = np.where(np.isin(df.index, test_idx))[0]
    
    df['split'] = 'none'
    df.loc[train_pos, 'split'] = 'train'
    df.loc[test_pos, 'split'] = 'test'
    
    # Inject predictions for each target column
    for target in comp_cols:
        if target not in train_preds_dict:
            continue
        
        all_preds = np.full(len(df), np.nan, dtype=float)
        all_preds[train_pos] = train_preds_dict[target][merged_train_mask]
        all_preds[test_pos]  = test_preds_dict[target][merged_test_mask]
        df[f'pred_{target}'] = all_preds
    
    if trial_col not in df.columns:
        trial_col = 'Label'
        
    # ==========================================
    # FINAL TRIAL AGGREGATION
    # ==========================================
    agg_dict = {}
    valid_targets = [t for t in comp_cols if f'pred_{t}' in df.columns and t in df.columns]
    
    for target in valid_targets:
        agg_dict[f'pred_{target}'] = 'mean'
        agg_dict[target] = 'first'
            
    final_agg_df = df.groupby(['par', trial_col, 'split']).agg(agg_dict).reset_index()
    
    # Calculate Summed Totals
    pred_cols = [f'pred_{t}' for t in valid_targets]
    true_cols = valid_targets
    
    # Sum across the rows for both predictions and true scores
    final_agg_df['trial_pred_total'] = final_agg_df[pred_cols].sum(axis=1, skipna=False)
    final_agg_df['trial_true_total'] = final_agg_df[true_cols].sum(axis=1, skipna=False)
    
    # ==========================================
    # METRICS CALCULATION (On Totals Only)
    # ==========================================
    results = {}
    
    train_trials = final_agg_df[final_agg_df['split'] == 'train'].dropna(subset=['trial_pred_total', 'trial_true_total'])
    test_trials  = final_agg_df[final_agg_df['split'] == 'test'].dropna(subset=['trial_pred_total', 'trial_true_total'])
    
    # Train Metrics
    if len(train_trials) > 1:
        results[f"{prefix}total_mae_train"] = mean_absolute_error(train_trials['trial_true_total'], train_trials['trial_pred_total'])
        results[f"{prefix}total_spearman_train"] = spearmanr(train_trials['trial_pred_total'], train_trials['trial_true_total'])[0]
        results[f"{prefix}total_pearson_train"] = pearsonr(train_trials['trial_pred_total'], train_trials['trial_true_total'])[0]
        
    # Test Metrics
    if len(test_trials) > 1:
        results[f"{prefix}total_mae_test"] = mean_absolute_error(test_trials['trial_true_total'], test_trials['trial_pred_total'])
        results[f"{prefix}total_spearman_test"] = spearmanr(test_trials['trial_pred_total'], test_trials['trial_true_total'])[0]
        results[f"{prefix}total_pearson_test"] = pearsonr(test_trials['trial_pred_total'], test_trials['trial_true_total'])[0]

    return results, final_agg_df

def evaluate_summed_rnc_representations(
    method_name, save_folder, outputs1, outputs2, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    save_excel=True, trial_col='Trial', probe_type='ridgecv'
):
    os.makedirs(save_folder, exist_ok=True)
    rnc_results = {}

    # Unpack outputs 
    y_train, train_indices, y_test, test_indices = outputs1
    
    labels_f, persons_f, trials_f, loaded_osats_f = None, None, None, None
    if len(outputs2) >= 2:
        labels_f, persons_f = outputs2[0], outputs2[1]
    if len(outputs2) >= 3:
        trials_f = outputs2[2]
    if len(outputs2) >= 4:
        loaded_osats_f = outputs2[3]

    if trials_f is None or len(trials_f) == 0:
        trials_f = np.zeros(len(persons_f))
        trial_col = 'Label'

    # Build Full DataFrames & Sync with comp_file
    y_train_df = pd.DataFrame(y_train, index=train_indices)
    y_test_df  = pd.DataFrame(y_test, index=test_indices)
    y_full = pd.concat([y_train_df, y_test_df]).sort_index().values
    
    temp_dict = {
        'par': persons_f,
        trial_col: trials_f,
        'y_vec': list(y_full)
    }
    if labels_f is not None:
        temp_dict['Label'] = labels_f

    temp_df = pd.DataFrame(temp_dict)
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
    if trial_col != 'Label' and 'Label' in temp_df.columns and 'Label' in comp_file.columns:
        temp_df_merge = temp_df.drop(columns=['Label'])
    else:
        temp_df_merge = temp_df
        
    merged = temp_df_merge.merge(comp_file, on=['par', trial_col], how='left')

    if 'Label' not in merged.columns and labels_f is not None:
        merged['Label'] = labels_f

    # ------------------------------------------------------------------ #
    # LINEAR / NON-LINEAR PROBING
    # ------------------------------------------------------------------ #
    train_preds_dict = {}
    test_preds_dict = {}
    
    y_train_all = np.stack(merged.iloc[train_indices]['y_vec'].values)
    y_test_all = np.stack(merged.iloc[test_indices]['y_vec'].values)

    # === MULTI-OUTPUT MLP PATH ===
    if probe_type.lower() == 'mlp':
        # Drop rows where ANY of the target OSAT scores are missing
        train_data = merged.iloc[train_indices].dropna(subset=comp_cols)
        
        if not train_data.empty:
            y_train_fit = np.stack(train_data['y_vec'].values)
            targets_train_fit = train_data[comp_cols].values # (N_samples, N_targets)
            
            # Shallow MLP (1 hidden layer of 32) to act as a non-linear probe
            # L2 penalty (alpha=0.01) helps prevent overfitting on tiny datasets
            regressor = MLPRegressor(
                hidden_layer_sizes=(32,), 
                activation='relu',
                alpha=0.01, 
                max_iter=1000, 
                random_state=42,
                early_stopping=True
            )
            regressor.fit(y_train_fit, targets_train_fit)
            
            # Predict all targets at once
            train_preds_all = regressor.predict(y_train_all)
            test_preds_all = regressor.predict(y_test_all)
            
            # Distribute multi-output predictions back into the dict for aggregation
            for idx, target_col in enumerate(comp_cols):
                train_preds_dict[target_col] = train_preds_all[:, idx]
                test_preds_dict[target_col] = test_preds_all[:, idx]

    # === SINGLE-TARGET LINEAR PROBE PATH ===
    else:
        for target_col in comp_cols:
            if target_col not in merged.columns:
                print(f"[Warning] Target '{target_col}' not found. Skipping.")
                continue

            train_data = merged.iloc[train_indices].dropna(subset=[target_col])
            if train_data.empty:
                continue

            y_train_fit = np.stack(train_data['y_vec'].values)
            target_train_fit = train_data[target_col].values

            # Select Probe Type
            if probe_type.lower() == 'lasso':
                regressor = Lasso(alpha=1.0)
            elif probe_type.lower() == 'svr':
                regressor = LinearSVR(max_iter=10000, random_state=42)
            elif probe_type.lower() == 'ridgecv':
                regressor = RidgeCV(alphas=(0.1, 1.0, 10.0))
            elif probe_type.lower() == 'elasticnetcv':
                regressor = ElasticNetCV(cv=5, random_state=42)
            else:
                regressor = Ridge(alpha=1.0)
                
            regressor.fit(y_train_fit, target_train_fit)
            
            # Predict on ALL windows
            train_preds_dict[target_col] = regressor.predict(y_train_all)
            test_preds_dict[target_col] = regressor.predict(y_test_all)

    # ------------------------------------------------------------------ #
    # Trial-Level Aggregation Metrics
    # ------------------------------------------------------------------ #
    trial_metrics, test_trials = compute_summed_trial_metrics(
        merged, train_indices, test_indices, 
        train_preds_dict, test_preds_dict, trial_col, comp_cols, prefix=""
    )
    rnc_results.update(trial_metrics)

    # ------------------------------------------------------------------ #
    # SAVE TO EXCEL
    # ------------------------------------------------------------------ #
    if save_excel:
        reg_file = os.path.join(results_dir, 'rnc_summed_regression_results.xlsx')
        _append_to_excel(reg_file, method_name, rnc_results)

    return rnc_results, test_trials

def _append_to_excel(file_path, method_name, results_dict):
    exists = os.path.exists(file_path)
    if exists:
        with pd.ExcelFile(file_path) as xls:
            df = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df['method'] == method_name) | df['method'].str.startswith(method_name + ' run')
        run_count = len(df[matching]) + 1
    else:
        df = pd.DataFrame()
        run_count = 1

    final_method = f"{method_name} run{run_count}" if run_count > 1 else method_name
    new_row = pd.DataFrame([{'method': final_method, **results_dict}])
    
    df = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a': writer_kwargs['if_sheet_exists'] = 'replace'
    
    with pd.ExcelWriter(file_path, **writer_kwargs) as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)

def evaluate_summed_rnc_multi_runs(
    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    trial_col='Trial', probe_type='ridgecv'
):
    print(f"Starting Summed-Target Regression Evaluation for: {method_name} using {probe_type.upper()}")
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs_run*.npz')))
    if not run_files:
        run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs*.npz')))
        
    if not run_files:
        print("No output files found.")
        return

    all_metrics = []
    all_trials = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        if 'post_train_feats' in keys:
            y_train = loaded_data['post_train_feats']
            i_train = loaded_data['post_train_idx']
            y_test = loaded_data['post_test_feats']
            i_test = loaded_data['post_test_idx']
        elif 'y_train_kmeans' in keys:
            y_train = loaded_data['y_train_kmeans']
            i_train = loaded_data['train_indices']
            y_test = loaded_data['y_test_kmeans']
            i_test = loaded_data['test_indices']
        else:
            continue
            
        outputs1 = (y_train, i_train, y_test, i_test)
        
        labels = loaded_data['labels'] if 'labels' in keys else None
        persons = loaded_data['persons'] if 'persons' in keys else None
        trials = loaded_data['trials'] if 'trials' in keys else None
        osats = loaded_data['osats'] if 'osats' in keys else None

        outputs2 = (labels, persons, trials, osats)
        run_save_folder = os.path.join(SAVE_DIR_BASE, f"plots_run{i}")
        
        metrics, test_trials = evaluate_summed_rnc_representations(
            method_name, run_save_folder, outputs1, outputs2, 
            comp_file, comp_cols, results_dir, name_mapping, 
            label_dict, save_excel=False, trial_col=trial_col, probe_type=probe_type
        )
        
        if not metrics:
            continue
            
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)
        all_trials.append(test_trials)

    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        mean_metrics = df_all.mean().to_dict()
        
        print("\n=== Aggregated Results ===")
        print(df_all.mean())
        
        # Calculate Overall Test Spearman on the Summed Totals across all runs
        if all_trials:
            tr_all = pd.concat(all_trials)
            if 'trial_pred_total' in tr_all.columns and 'trial_true_total' in tr_all.columns:
                tr_valid = tr_all.dropna(subset=['trial_pred_total', 'trial_true_total'])
                if len(tr_valid) > 1:
                    rho_test, _ = spearmanr(tr_valid['trial_pred_total'], tr_valid['trial_true_total'])
                    mean_metrics["overall_spearman_test_total"] = rho_test
                    print(f"Overall Summed Test Spearman: {rho_test:.4f}")

        # Save Regression Metrics to the new file name
        _append_to_excel(os.path.join(results_dir, 'rnc_summed_regression_results.xlsx'), f"{method_name} Mean", mean_metrics)

        print("\nSummed-Target Mean results saved to Excel.")
        return mean_metrics
    

import os
import glob
import pickle
import random
import numpy as np
import h5py
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler,RobustScaler,StandardScaler
import os

def preprocess_and_store_hdf5(
    root_dir, log_dir, person_list, PREPROCESS_DIR, LOGS_DIR,
    IMG_SIZE, CLIP_LEN, name_mapping, game="TargetGame",
    perm=None, log_fps=30, image_fps=30, augment_dir=None, nan_map=None, scale_ind=[20,21], overlap=30,
    lab_list=['baseline','iterativeconvergence1', 'testblock1','iterativeconvergence2', 'testblock2'],
    Fname_cat = {
    "baseline": 'baseline',
    'iterativeconvergence1':'iter1',
    'testblock1': "test1",
    'iterativeconvergence2':'iter2',
    'testblock2': "test2",
        }, drop_cols = ['Timestamp'], trial_col=""                    
                                                    ):
    
    os.makedirs(PREPROCESS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    if augment_dir:
        os.makedirs(augment_dir, exist_ok=True)

    label_list = list(Fname_cat.values())
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # ---------- Process each person ----------
    for person in tqdm(person_list, desc="Processing persons"):
        anonymized_person = name_mapping.get(person, person)
        g_name = game_dict.get(game,game)

        if root_dir is not None:
            game_path = os.path.join(root_dir, person, game)
            if not os.path.exists(game_path):
                print(f"Warning: Missing game folder for {person}: {game_path}")
                continue
            subfolders = [f for f in os.listdir(game_path)
                          if os.path.isdir(os.path.join(game_path, f))]
        else:
            subfolders = lab_list

        for subfolder in subfolders:
            subfolder_lower = subfolder.lower()
            category = next((ph for ph in lab_list if ph in subfolder_lower), None)
            if category is None:
                continue
            category = Fname_cat[category]

            # ---------- 2a. Load images ----------
            image_files = []
            has_images = False
            if root_dir is not None:
                subfolder_path = os.path.join(game_path, subfolder)
                image_files = sorted(
                    glob.glob(os.path.join(subfolder_path, "*.[pj][np][gG]*"))
                )
                if not image_files:
                    print(f"Warning: No images found in {subfolder_path}")
                else:
                    has_images = True
                    original_fps = 30
                    step = max(1, int(round(original_fps / image_fps)))
                    image_files = image_files[::step]

            # ---------- 2b. Load ALL matching logs ----------
            path = os.path.join(log_dir, f"{g_name}.pkl")
            if not os.path.exists(path):
                print(f"Warning: Log file not found for {person}/{category}")
                continue
            with open(path, "rb") as f:
                log_files = pickle.load(f)

            matching_files = [
                file for file in log_files
                if (str(person) in str(file['par'][0])) and (str(label_list.index(category)) == str(file['label'][0]))]

            # Collect ALL clips from ALL matching log files
            all_log_clips = []
            all_timestamps_clips = []
            all_trial_clips = []
            for log_file in matching_files:
                log_df = log_file
                if trial_col:
                    if trial_col in log_df.columns:
                        trials=log_df[trial_col].values
                # Check if Timestamp column exists; if not, generate it using log_fps
                if "Timestamp" in log_df.columns:
                    timestamps = log_df["Timestamp"].values.astype(float)
                else:
                    timestamps = np.arange(len(log_df)) / float(log_fps)
                
                # Use errors='ignore' to prevent KeyError if 'Timestamp' is missing from df
                feature_values = log_df.drop(columns=drop_cols, errors='ignore').values

                # ---------- 2c. Resample logs to log_fps ----------
                if len(timestamps) > 1:
                    t_start, t_end = timestamps[0], timestamps[-1]
                    num_samples = int(np.floor((t_end - t_start) * log_fps)) + 1
                    target_times = np.linspace(t_start, t_end, num_samples)

                    resampled_features = np.zeros((len(target_times), feature_values.shape[1]))
                    
                    for j in range(feature_values.shape[1]):
                        if j in scale_ind:
                            bins = np.linspace(t_start, t_end, num_samples + 1)
                            digitized = np.digitize(timestamps, bins)
                            for i in range(len(target_times)):
                                mask = digitized == (i + 1)
                                if np.any(mask):
                                    resampled_features[i, j] = np.max(feature_values[mask, j])
                                else:
                                    resampled_features[i, j] = 0
                        else:
                            resampled_features[:, j] = np.interp(
                                target_times, timestamps, feature_values[:, j]
                            )
                else:
                    target_times = timestamps
                    resampled_features = feature_values

                # No global normalization applied
                norm_features = np.copy(resampled_features)
                # Simple NaN replacement to avoid downstream issues
                norm_features = np.where(np.isnan(norm_features), 0, norm_features)

                # Clip length
                if has_images:
                    image_clip_len = CLIP_LEN
                    log_clip_len = max(1, int(round(CLIP_LEN * log_fps / image_fps)))
                else:
                    image_clip_len = None
                    log_clip_len = CLIP_LEN

                # Overlap & stride
                log_overlap = int(round(overlap * log_fps / image_fps))
                log_stride = log_clip_len - log_overlap

                # ---------- 2d. Split into clips (discard incomplete) ----------
                for start_idx in range(0, len(target_times) - log_clip_len + 1, log_stride):
                    seg_times = target_times[start_idx:start_idx + log_clip_len]
                    seg_values = norm_features[start_idx:start_idx + log_clip_len]
                    trial_values = trials[start_idx:start_idx + log_clip_len] if trial_col else None
                    all_log_clips.append(seg_values)
                    all_timestamps_clips.append(seg_times)
                    if trial_col and trial_values is not None:
                        all_trial_clips.append(np.median(trial_values))  # Adjust the modulus value as needed

            # ---------- 2e. Save ALL logs in ONE file ----------
            if all_log_clips:
                log_h5_path = os.path.join(LOGS_DIR, f"{anonymized_person}_{category}_logs.h5")
                with h5py.File(log_h5_path, "w") as f_log:
                    f_log.create_dataset("logs", data=np.stack(all_log_clips, axis=0), dtype="float32")
                    f_log.create_dataset("timestamps", data=np.stack(all_timestamps_clips, axis=0), dtype="float32")
                    if trial_col and all_trial_clips:
                        f_log.create_dataset("trials", data=np.array(all_trial_clips), dtype="int32")
                    f_log.attrs["person"] = anonymized_person
                    f_log.attrs["category"] = category
                    f_log.attrs["num_clips"] = len(all_log_clips)
                    f_log.attrs["clip_len"] = log_clip_len
                    
                print(f"Saved {len(all_log_clips)} log clips for {anonymized_person}/{category}")

            # ---------- 2f. Split images into clips (if available) ----------
            clips = []
            aug_clips = []
            if has_images:
                image_overlap = overlap
                image_stride = image_clip_len - image_overlap
                for start_idx in range(0, len(image_files) - image_clip_len + 1, image_stride):
                    clip_files = image_files[start_idx:start_idx + image_clip_len]

                    # Original clip
                    clip = torch.stack([
                        transform(Image.open(f).convert("RGB"))
                        for f in clip_files
                    ])
                    if perm is not None:
                        clip = clip.view(image_clip_len, -1)[:, perm].view(image_clip_len, 3, IMG_SIZE, IMG_SIZE)
                    clips.append(clip.numpy())

                    # Augmented clip
                    if augment_dir:
                        cj = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
                        _, brightness_factor, contrast_factor, saturation_factor, hue_factor = cj.get_params(
                            cj.brightness, cj.contrast, cj.saturation, cj.hue
                        )
                        do_flip = random.random() < 0.5
                        rotation_degrees = random.uniform(-10, 10)

                        aug_clip_list = []
                        for f in clip_files:
                            img = Image.open(f).convert("RGB")
                            if do_flip:
                                img = TF.hflip(img)
                            img = TF.rotate(img, rotation_degrees)
                            img = TF.adjust_brightness(img, brightness_factor)
                            img = TF.adjust_contrast(img, contrast_factor)
                            img = TF.adjust_saturation(img, saturation_factor)
                            img = TF.adjust_hue(img, hue_factor)
                            img = TF.resize(img, IMG_SIZE)
                            img = TF.center_crop(img, IMG_SIZE)
                            img = TF.to_tensor(img)
                            img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                            aug_clip_list.append(img)
                        aug_clip = torch.stack(aug_clip_list)
                        if perm is not None:
                            aug_clip = aug_clip.view(image_clip_len, -1)[:, perm].view(image_clip_len, 3, IMG_SIZE, IMG_SIZE)
                        aug_clips.append(aug_clip.numpy())

                # Save original images
                clip_h5_path = os.path.join(PREPROCESS_DIR, f"{anonymized_person}_{category}.h5")
                with h5py.File(clip_h5_path, "w") as f_clip:
                    f_clip.create_dataset("clips", data=np.stack(clips, axis=0), dtype="float32")
                    f_clip.attrs["person"] = anonymized_person
                    f_clip.attrs["category"] = category
                    f_clip.attrs["num_clips"] = len(clips)
                    f_clip.attrs["clip_len"] = image_clip_len
                    f_clip.attrs["img_size"] = IMG_SIZE
                print(f"Saved {len(clips)} image clips for {anonymized_person}/{category}")

                # Save augmented
                if augment_dir and aug_clips:
                    aug_clip_h5_path = os.path.join(augment_dir, f"{anonymized_person}_{category}.h5")
                    with h5py.File(aug_clip_h5_path, "w") as f_aug:
                        f_aug.create_dataset("clips", data=np.stack(aug_clips, axis=0), dtype="float32")
                        f_aug.attrs["person"] = anonymized_person
                        f_aug.attrs["category"] = category
                        f_aug.attrs["num_clips"] = len(aug_clips)
                        f_aug.attrs["clip_len"] = image_clip_len
                        f_aug.attrs["img_size"] = IMG_SIZE
                    print(f"Saved {len(aug_clips)} augmented clips for {anonymized_person}/{category}")
 

## ------------------------------
class LogDataset(Dataset):
    
    def __init__(self, log_dir, context_len=512,
                 CATEGORY_TO_LABEL={"0": 0,"1": 1,"2": 2}
                 ):
        self.context_len = context_len
        self.past_clips = []
        self.persons = []
        self.category_labels = []
        self.person_indices = []
        self.trials = []
        
        if not os.path.exists(log_dir):
            ## Mock Data
            for i in range(50):
                full_clip = np.random.randn(context_len, 10).astype(np.float32)
                self.past_clips.append(full_clip)
                self.category_labels.append(0)
                self.persons.append(f"p{i%5}")
                self.person_indices.append(i%5)
                self.trials.append(0)
            self.num_features = 10
            return

        log_files = sorted(glob.glob(os.path.join(log_dir, "*_logs.h5")))
        with h5py.File(log_files[0], "r") as f:
            self.num_features = f["logs"][0].shape[1]
        
        person_idx = 0
        person_map = {}
        for log_file in tqdm(log_files, desc="Loading"): 
            with h5py.File(log_file, "r") as f:
                logs = f["logs"][:]
                person = f.attrs["person"].replace('_', '-')
                category = f.attrs["category"].replace('_', '-')
                
                # Check if trials exist safely
                has_trials = "trials" in f.keys()
                if has_trials:
                    trials = f["trials"][:]
                    
                if category not in CATEGORY_TO_LABEL: continue
                label = CATEGORY_TO_LABEL[category]
                if person not in person_map:
                    person_map[person] = person_idx
                    person_idx += 1
                
                for i in range(logs.shape[0]):
                    raw_clip = logs[i].astype(np.float32)
                    if raw_clip.shape[0] >= self.context_len:
                        past = raw_clip[:self.context_len]
                        self.past_clips.append(past)
                        self.category_labels.append(label)
                        self.persons.append(person)
                        self.person_indices.append(person_map[person])
                        
                        if has_trials:
                            self.trials.append(trials[i])
    
    def __len__(self): return len(self.past_clips)
    def __getitem__(self, idx):
        return {
            "past_values": torch.from_numpy(self.past_clips[idx]).float(),
            "person_index": torch.tensor(self.person_indices[idx], dtype=torch.long),
        }
    def get_persons(self): return self.persons
    def get_categories(self): return self.category_labels
    def get_trials(self): 
        return self.trials if len(self.trials) > 0 else None



def leave_one_person_out_split(dataset, test_person):
    persons = np.array(dataset.get_persons())
    train_indices = [i for i, p in enumerate(persons) if p != test_person]
    test_indices = [i for i, p in enumerate(persons) if p == test_person]
    
    # Preserve original raw clips to avoid recursive scaling across folds
    if not hasattr(dataset, 'raw_past_clips'):
        dataset.raw_past_clips = [np.copy(clip) for clip in dataset.past_clips]
        
    scaler = RobustScaler()
    
    # 1. Gather train data from raw: shape (N_train, T, F)
    if len(train_indices) > 0:
        train_data = np.stack([dataset.raw_past_clips[i] for i in train_indices])
        N_tr, T, F = train_data.shape
        
        # Fit and transform train data (reshaping to 2D for scaler)
        train_scaled_2d = scaler.fit_transform(train_data.reshape(-1, F))
        train_scaled = train_scaled_2d.reshape(N_tr, T, F)
        
        # Update dataset with scaled train data
        for idx, i in enumerate(train_indices):
            dataset.past_clips[i] = train_scaled[idx]
            
    # 2. Gather and transform test data
    if len(test_indices) > 0:
        test_data = np.stack([dataset.raw_past_clips[i] for i in test_indices])
        N_te, T, F = test_data.shape
        
        # Transform test data using the fitted scaler
        test_scaled_2d = scaler.transform(test_data.reshape(-1, F))
        test_scaled = test_scaled_2d.reshape(N_te, T, F)
        
        # Update dataset with scaled test data
        for idx, i in enumerate(test_indices):
            dataset.past_clips[i] = test_scaled[idx]

    return train_indices, test_indices

#

import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from scipy.stats import spearmanr, pearsonr

def evaluate_trial_representations(
    method_name, save_folder, train_data, test_data, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    save_excel=True, trial_col='Trial'
):
    os.makedirs(save_folder, exist_ok=True)
    trial_results = {}

    # ------------------------------------------------------------------ #
    # Unpack outputs (Native Trial-Level Data)
    # ------------------------------------------------------------------ #
    y_train, p_train, t_train, osats_train = train_data
    y_test, p_test, t_test, osats_test = test_data

    # ------------------------------------------------------------------ #
    # Build Full DataFrames & Sync with comp_file
    # ------------------------------------------------------------------ #
    train_df = pd.DataFrame({'par': p_train, trial_col: t_train, 'y_vec': list(y_train), 'fallback_osats': osats_train})
    test_df = pd.DataFrame({'par': p_test, trial_col: t_test, 'y_vec': list(y_test), 'fallback_osats': osats_test})

    train_df['split'] = 'train'
    test_df['split'] = 'test'
    temp_df = pd.concat([train_df, test_df], ignore_index=True)
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

    # Participant mapping for comp_file
    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    # Merge
    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
    merged = temp_df.merge(comp_file, on=['par', trial_col], how='left')

    # Determine Target Column
    target_col = comp_cols[0]
    
    # Fallback to npz OSATS if excel target is missing
    if target_col not in merged.columns:
        merged[target_col] = merged['fallback_osats']

    # ------------------------------------------------------------------ #
    # LINEAR PROBING: Trial Feature -> Continuous OSATS
    # ------------------------------------------------------------------ #
    train_subset = merged[(merged['split'] == 'train')].dropna(subset=[target_col])
    test_subset = merged[(merged['split'] == 'test')].dropna(subset=[target_col])

    if train_subset.empty or test_subset.empty:
        print(f"[Warning] Insufficient non-NaN targets for {method_name}. Skipping regression.")
        return {}, pd.DataFrame()

    y_train_fit = np.stack(train_subset['y_vec'].values)
    target_train_fit = train_subset[target_col].values

    y_test_fit = np.stack(test_subset['y_vec'].values)
    target_test_fit = test_subset[target_col].values

    # Fit RidgeCV (Automatically finds best Alpha)
    regressor = RidgeCV(alphas=( 10, 100, 1000))
    # regressor = LinearSVR(max_iter=10, random_state=42)
    # regressor = MLPRegressor(hidden_layer_sizes=(32,),activation='logistic',alpha=0.01, 
    #             max_iter=1000, random_state=42, early_stopping=True)
    
    regressor.fit(y_train_fit, target_train_fit)
    
    # Predict directly on the trial vectors
    train_preds = regressor.predict(y_train_fit)
    test_preds = regressor.predict(y_test_fit)
    
    # Store predictions in dataframe for overall evaluation later
    train_subset = train_subset.copy()
    test_subset = test_subset.copy()
    train_subset['trial_pred_score'] = train_preds
    train_subset['trial_true_score'] = target_train_fit
    test_subset['trial_pred_score'] = test_preds
    test_subset['trial_true_score'] = target_test_fit

    # ------------------------------------------------------------------ #
    # Calculate Metrics (Directly at the Trial Level)
    # ------------------------------------------------------------------ #
    if len(train_preds) > 1:
        trial_results["trial_mae_train"] = mean_absolute_error(target_train_fit, train_preds)
        trial_results["trial_spearman_train"] = spearmanr(target_train_fit, train_preds)[0]
        trial_results["trial_pearson_train"] = pearsonr(target_train_fit, train_preds)[0]

    if len(test_preds) > 1:
        trial_results["trial_mae_test"] = mean_absolute_error(target_test_fit, test_preds)
        trial_results["trial_spearman_test"] = spearmanr(target_test_fit, test_preds)[0]
        trial_results["trial_pearson_test"] = pearsonr(target_test_fit, test_preds)[0]

    # ------------------------------------------------------------------ #
    # VISUALIZATION: PCA Colored by Continuous Score
    # ------------------------------------------------------------------ #
    if y_test_fit.shape[1] >= 2 and len(test_preds) > 0:
        n_comp = min(3, y_test_fit.shape[1])
        pca_viz = PCA(n_components=n_comp, random_state=42)
        y_test_pca = pca_viz.fit_transform(y_test_fit)
        
        fig_pca = go.Figure()
        
        if n_comp == 3:
            fig_pca.add_trace(go.Scatter3d(
                x=y_test_pca[:, 0], y=y_test_pca[:, 1], z=y_test_pca[:, 2],
                mode='markers',
                marker=dict(
                    size=8, 
                    color=test_preds,
                    colorscale='Viridis', 
                    colorbar=dict(title=f"Predicted {target_col}"),
                    opacity=0.8, line=dict(color='black', width=0.5)
                ),
                text=[f"True {target_col}: {t:.2f}<br>Pred {target_col}: {p:.2f}" for t, p in zip(target_test_fit, test_preds)],
                showlegend=False
            ))
            fig_pca.update_layout(title=f'Test Set Trial PCA (Colored by Pred {target_col})', scene=dict(xaxis_title='PC 1', yaxis_title='PC 2', zaxis_title='PC 3'))
            fig_pca.write_html(os.path.join(save_folder, 'test_pca_continuous.html'))

    # ------------------------------------------------------------------ #
    # SAVE TO EXCEL
    # ------------------------------------------------------------------ #
    if save_excel:
        reg_file = os.path.join(results_dir, 'trial_regression_results.xlsx')
        _append_to_excel(reg_file, method_name, trial_results)

    return trial_results, test_subset

def _append_to_excel(file_path, method_name, results_dict):
    exists = os.path.exists(file_path)
    if exists:
        with pd.ExcelFile(file_path) as xls:
            df = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df['method'] == method_name) | df['method'].str.startswith(method_name + ' run')
        run_count = len(df[matching]) + 1
    else:
        df = pd.DataFrame()
        run_count = 1

    final_method = f"{method_name} run{run_count}" if run_count > 1 else method_name
    new_row = pd.DataFrame([{'method': final_method, **results_dict}])
    
    df = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a': writer_kwargs['if_sheet_exists'] = 'replace'
    
    with pd.ExcelWriter(file_path, **writer_kwargs) as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)

def evaluate_trial_multi_runs(
    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    trial_col='Trial'
):
    print(f"Starting Trial-Level Regression Evaluation for: {method_name}")
    import os
    print(os)
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs*.npz')))
        
    if not run_files:
        print("No output files found.")
        return

    all_metrics = []
    all_trials = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        # 1. Safely extract Trial-Level Outputs
        if 'post_train_feats' not in keys or 'train_osats' not in keys:
            print(f"Skipping {npz_path}: Missing trial-level features.")
            continue
            
        y_train = loaded_data['post_train_feats']
        p_train = loaded_data['train_persons']
        t_train = loaded_data['train_trials']
        osats_train = loaded_data['train_osats']
        
        y_test = loaded_data['post_test_feats']
        p_test = loaded_data['test_persons']
        t_test = loaded_data['test_trials']
        osats_test = loaded_data['test_osats']

        train_data = (y_train, p_train, t_train, osats_train)
        test_data = (y_test, p_test, t_test, osats_test)

        run_save_folder = os.path.join(SAVE_DIR_BASE, f"plots_run{i}")
        
        metrics, test_trials = evaluate_trial_representations(
            method_name, run_save_folder, train_data, test_data, 
            comp_file, comp_cols, results_dir, name_mapping, 
            label_dict, save_excel=False, trial_col=trial_col
        )
        
        if not metrics:
            continue
            
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)
        all_trials.append(test_trials)

    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        mean_metrics = df_all.mean().to_dict()
        
        print("\n=== Aggregated Results ===")
        print(df_all.mean())

        # Overall Spearman correlation across ALL aggregated test trials
        if all_trials:
            tr_all = pd.concat(all_trials)
            if len(tr_all) > 1:
                rho_test, _ = spearmanr(tr_all['trial_pred_score'], tr_all['trial_true_score'])
                mean_metrics[f"overall_spearman_test"] = rho_test
                print(f"Overall Test Spearman: {rho_test:.4f}")
                
        # Save Regression Metrics
        reg_keys = ['mae', 'spearman', 'pearson',"overall_spearman_test"]
        reg_res = {k: v for k, v in mean_metrics.items() if any(x in k for x in reg_keys)}
        _append_to_excel(os.path.join(results_dir, 'trial_regression_results.xlsx'), f"{method_name} Mean", reg_res)

        print("\nMean results saved to Excel.")
        return mean_metrics
    


    import os
import glob
import h5py
import torch
import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm

## =====================================================================
## DATASET 1: LogDatasetN (For Window-Level Models like standard DTCR/DTCC)
## =====================================================================
class LogDatasetN(Dataset):
    """
    Reads pre-windowed logs where 1 file = 1 trial.
    Unpacks them so __getitem__ returns a single WINDOW.
    """
    def __init__(self, log_dir, CATEGORY_TO_LABEL={"0": 0, "1": 1, "2": 2}):
        self.past_clips = []
        self.persons = []
        self.category_labels = []
        self.person_indices = []
        self.trials = []
        
        if not os.path.exists(log_dir):
            print(f"[WARNING] {log_dir} not found. Generating mock data.")
            self.num_features = 10
            return

        log_files = sorted(glob.glob(os.path.join(log_dir, "*_logs.h5")))
        if not log_files:
            raise FileNotFoundError(f"No _logs.h5 files found in {log_dir}")
            
        with h5py.File(log_files[0], "r") as f:
            self.num_features = f["logs"].shape[2] # Shape is (N_win, T, F)
        
        person_idx = 0
        person_map = {}
        
        for log_file in tqdm(log_files, desc="Loading Windowed Logs"): 
            with h5py.File(log_file, "r") as f:
                # clips is already shape: (N_windows, samples_per_window, num_features)
                clips = f["logs"][:] 
                
                person = f.attrs.get("person", "Unknown").replace('_', '-')
                category = f.attrs.get("category", "Unknown").replace('_', '-')
                trial_num = int(f.attrs.get("trial", 0))
                
                if category not in CATEGORY_TO_LABEL: 
                    continue
                    
                label = CATEGORY_TO_LABEL[category]
                
                if person not in person_map:
                    person_map[person] = person_idx
                    person_idx += 1
                
                # Unpack the windows so each row in the dataset is 1 window
                for i in range(clips.shape[0]):
                    self.past_clips.append(clips[i])
                    self.category_labels.append(label)
                    self.persons.append(person)
                    self.person_indices.append(person_map[person])
                    self.trials.append(trial_num)
    
    def __len__(self): 
        return len(self.past_clips)
        
    def __getitem__(self, idx):
        return {
            "past_values": torch.from_numpy(self.past_clips[idx]).float(),
            "person_index": torch.tensor(self.person_indices[idx], dtype=torch.long),
        }
        
    def get_persons(self): return self.persons
    def get_categories(self): return self.category_labels
    def get_trials(self): return self.trials


## =====================================================================
## DATASET 2: TrialLogDatasetN (For Trial-Level Models like TCN DTCR)
## =====================================================================
class TrialLogDatasetN(Dataset):
    """
    Reads pre-windowed logs where 1 file = 1 trial.
    __getitem__ returns ALL windows belonging to that single surgical trial.
    """
    def __init__(self, log_dir, osats_df=None, osats_cols=['Participant', 'Trail', 'osat']):
        self.trials_data = [] 
        self.persons = []
        
        # Build OSATS lookup dictionary
        self.osats_lookup = {}
        if osats_df is not None:
            person_col, trial_col, score_col = osats_cols
            for _, row in osats_df.iterrows():
                p = str(row[person_col]).replace('_', '-')
                t = int(row[trial_col])
                self.osats_lookup[(p, t)] = float(row[score_col])

        if not os.path.exists(log_dir):
            print(f"[WARNING] {log_dir} not found. Generating mock trial data.")
            self.num_features = 10
            return

        log_files = sorted(glob.glob(os.path.join(log_dir, "*_logs.h5")))
        if not log_files:
            raise FileNotFoundError(f"No _logs.h5 files found in {log_dir}")
            
        with h5py.File(log_files[0], "r") as f:
            self.num_features = f["logs"].shape[2] # Shape is (N_win, T, F)
        
        for file_path in tqdm(log_files, desc="Loading Trial Logs"): 
            with h5py.File(file_path, "r") as f:
                # clips is already shape: (N_windows, samples_per_window, num_features)
                clips = f["logs"][:] 
                person = str(f.attrs.get("person", "")).replace('_', '-')
                trial_num = int(f.attrs.get("trial", 0))
                
                # Verify OSATS exists for this specific person and trial
                if (person, trial_num) not in self.osats_lookup: 
                    continue 
                trial_osats = self.osats_lookup[(person, trial_num)]
                if np.isnan(trial_osats): 
                    continue 

                self.trials_data.append({
                    "clips": clips, 
                    "person": person,
                    "osats": trial_osats,
                    "trial_num": trial_num
                })
                self.persons.append(person)
    
    def __len__(self): 
        return len(self.trials_data)
    
    def __getitem__(self, idx):
        trial = self.trials_data[idx]
        return {
            "trial_clips": torch.from_numpy(trial["clips"]).float(),
            "osats_score": torch.tensor(trial["osats"], dtype=torch.float),
            "person": trial["person"]
        }
        
    def get_persons(self): return self.persons


import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, accuracy_score, adjusted_rand_score, normalized_mutual_info_score, confusion_matrix
from scipy.stats import spearmanr, pearsonr
from scipy.optimize import linear_sum_assignment

# ------------------------------------------------------------------ #
import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score, adjusted_rand_score, normalized_mutual_info_score, confusion_matrix
from scipy.stats import spearmanr, pearsonr
from scipy.optimize import linear_sum_assignment

try:
    import hdbscan
except ImportError:
    hdbscan = None

# ------------------------------------------------------------------ #
# Helper Functions
# ------------------------------------------------------------------ #
def align_clusters(y_true, y_pred):
    """
    Aligns arbitrary cluster labels to true labels using the Hungarian algorithm
    to maximize the overlap (Accuracy).
    """
    cm = confusion_matrix(y_true, y_pred)
    row_ind, col_ind = linear_sum_assignment(cm.max() - cm)
    mapping = {col: row for row, col in zip(row_ind, col_ind)}
    return mapping
 
def _append_to_excel(file_path, method_name, results_dict):
    exists = os.path.exists(file_path)
    if exists:
        with pd.ExcelFile(file_path) as xls:
            df = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df['method'] == method_name) | df['method'].str.startswith(method_name + ' run')
        run_count = len(df[matching]) + 1
    else:
        df = pd.DataFrame()
        run_count = 1

    final_method = f"{method_name} run{run_count}" if run_count > 1 else method_name
    new_row = pd.DataFrame([{'method': final_method, **results_dict}])
    
    df = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a': writer_kwargs['if_sheet_exists'] = 'replace'
    
    with pd.ExcelWriter(file_path, **writer_kwargs) as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)

# ------------------------------------------------------------------ #
# Plotting Function
# ------------------------------------------------------------------ #
import os
import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA
import os
import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from datetime import datetime


def plot_clustered_pca_3d(y_train_clust, labels_train, raw_train_preds, 
                          y_test_clust, labels_test, raw_test_preds, 
                          save_folder):
    """
    Fits PCA on the clustered latent features and plots them in 3D.
    - Colors represent the True Labels (e.g., Novice, Intermediate, Expert).
    - Marker shapes represent the Predicted Clusters.
    - Filled markers = Train, Border-only markers = Test.
    """
    # Ensure inputs are numpy arrays
    labels_train = np.array(labels_train)
    raw_train_preds = np.array(raw_train_preds)
    
    has_test = y_test_clust is not None and len(y_test_clust) > 0
    if has_test:
        labels_test = np.array(labels_test)
        raw_test_preds = np.array(raw_test_preds)
        unique_preds = np.unique(np.concatenate([raw_train_preds, raw_test_preds]))
        unique_labels = np.unique(np.concatenate([labels_train, labels_test]))
    else:
        unique_preds = np.unique(raw_train_preds)
        unique_labels = np.unique(labels_train)
    
    if y_train_clust.shape[1] >= 3 and len(raw_train_preds) > 0:
        # Fit PCA on train, transform both
        pca_viz = PCA(n_components=3, random_state=42)
        y_train_pca = pca_viz.fit_transform(y_train_clust)
        
        y_test_pca = pca_viz.transform(y_test_clust) if has_test else None
        
        fig_pca = go.Figure()
        
        # Replaced diamond with triangle-up
        symbols = ['circle', 'square', 'x', 'cross']
        
        label_map = {0: 'Novice', 1: 'Intermediate', 2: 'Expert'}
        # Distinct vibrant colors: Blue, Orange, Green
        color_map = {0: '#1f77b4', 1: '#ff7f0e', 2: '#2ca02c'} 
        
        datasets = [('Train', y_train_pca, labels_train, raw_train_preds)]
        if has_test:
            datasets.append(('Test', y_test_pca, labels_test, raw_test_preds))
            
        # --- 1. Plot Actual Data (Hidden from legend to keep it clean) ---
        for split, y_pca, labels, preds in datasets:
            for p_idx, pred_cluster in enumerate(unique_preds):
                marker_symbol = symbols[p_idx % len(symbols)]
                for true_label in unique_labels:
                    mask = (preds == pred_cluster) & (labels == true_label)
                    if not np.any(mask): continue
                    
                    color = color_map.get(true_label, '#808080')
                    label_name = label_map.get(true_label, f"Label {true_label}")
                    
                    if split == 'Train':
                        # Filled markers: Fully opaque
                        marker_kwargs = dict(
                            size=8, 
                            color=color, 
                            symbol=marker_symbol, 
                            opacity=1.0, 
                            line=dict(color='black', width=0.5)
                        )
                    else:
                        # Semi-transparent markers: Same color but faint, with a clear black border
                        # We convert the hex color to rgba with 0.3 opacity
                        # Note: plotly also accepts 'rgba(r, g, b, a)'
                        marker_kwargs = dict(
                            size=8, 
                            color=color, 
                            symbol=marker_symbol, 
                            opacity=0.6, # This makes the fill faint
                            line=dict(color='black', width=1.5) # Black border for definition
                        )
                        
                    hover_text = [f"{split}<br>True Label: {label_name}<br>Pred Cluster: {int(pred_cluster)}"] * np.sum(mask)
                    
                    fig_pca.add_trace(go.Scatter3d(
                        x=y_pca[mask, 0], y=y_pca[mask, 1], z=y_pca[mask, 2],
                        mode='markers',
                        marker=marker_kwargs,
                        text=hover_text,
                        hoverinfo='text',
                        showlegend=False # Rely on dummy traces for a clean organized legend
                    ))
        
        # --- 2. Add Dummy Traces for a Beautifully Organized Legend ---
        
        # A. True Labels (Colors)
        for true_label in unique_labels:
            label_name = label_map.get(true_label, f"Label {true_label}")
            color = color_map.get(true_label, '#808080')
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                name=label_name,
                marker=dict(size=10, color=color, symbol='circle'),
                legendgroup='Labels', 
                legendgrouptitle_text='True Skill Level' if true_label == unique_labels[0] else None
            ))
            
        # B. Predicted Clusters (Shapes)
        for p_idx, pred_cluster in enumerate(unique_preds):
            marker_symbol = symbols[p_idx % len(symbols)]
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                name=f'Cluster {int(pred_cluster)}',
                marker=dict(size=10, color='gray', symbol=marker_symbol),
                legendgroup='Clusters', 
                legendgrouptitle_text='Predicted Clusters' if p_idx == 0 else None
            ))
            
        
        # C. Dataset Split 
        if has_test:
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                name='Train (Solid)',
                marker=dict(size=10, color='gray', symbol='circle', opacity=1.0, line=dict(color='black', width=0.5)),
                legendgroup='Splits', legendgrouptitle_text='Dataset Split'
            ))
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                name='Test (Semi-Transparent)',
                marker=dict(size=10, color='gray', symbol='circle', opacity=0.6, line=dict(color='black', width=1.5)),
                legendgroup='Splits'
            ))
        
        fig_pca.update_layout(
            title='Train & Test PCA (Color: Skill, Shape: Cluster, Fill: Split)', 
            scene=dict(xaxis_title='PC 1', yaxis_title='PC 2', zaxis_title='PC 3'),
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        
        os.makedirs(save_folder, exist_ok=True)
        fig_pca.write_html(os.path.join(save_folder, 'pca_clusters.html'))
        print(f"Saved 3D PCA plot to {os.path.join(save_folder, 'pca_clusters.html')}")
 
# ------------------------------------------------------------------ #
# Main Evaluation Function
# ------------------------------------------------------------------ #
def evaluate_trial_representations(
    method_name, save_folder, train_data, test_data, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    save_excel=True, trial_col='Trial', class_label_col='Label',
    cluster_algo='kmeans'
):
    os.makedirs(save_folder, exist_ok=True)
    trial_results = {}

    # 1. Unpack outputs (Native Trial-Level Data)
    y_train, p_train, t_train, osats_train = train_data
    y_test, p_test, t_test, osats_test = test_data

    # 2. Build Full DataFrames & Sync with comp_file
    train_df = pd.DataFrame({'par': p_train, trial_col: t_train, 'y_vec': list(y_train), 'fallback_osats': osats_train})
    test_df = pd.DataFrame({'par': p_test, trial_col: t_test, 'y_vec': list(y_test), 'fallback_osats': osats_test})

    train_df['split'] = 'train'
    test_df['split'] = 'test'
    temp_df = pd.concat([train_df, test_df], ignore_index=True)
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

    # Participant mapping for comp_file
    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    # Merge
    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
    merged = temp_df.merge(comp_file, on=['par', trial_col], how='left')

    # Determine Target Column
    target_col = comp_cols[0]
    
    # Fallback to npz OSATS if excel target is missing
    if target_col not in merged.columns:
        merged[target_col] = merged['fallback_osats']

    # ------------------------------------------------------------------ #
    # PART A: LINEAR PROBING (Trial Feature -> Continuous OSATS)
    # ------------------------------------------------------------------ #
    train_subset = merged[(merged['split'] == 'train')].dropna(subset=[target_col])
    test_subset = merged[(merged['split'] == 'test')].dropna(subset=[target_col])

    if train_subset.empty or test_subset.empty:
        print(f"[Warning] Insufficient non-NaN targets for {method_name}. Skipping regression & clustering.")
        return {}, pd.DataFrame()

    y_train_fit = np.stack(train_subset['y_vec'].values)
    target_train_fit = train_subset[target_col].values

    y_test_fit = np.stack(test_subset['y_vec'].values)
    target_test_fit = test_subset[target_col].values

    # Fit RidgeCV (Trained strictly on train data)
    regressor = RidgeCV(alphas=(10, 100))
    regressor.fit(y_train_fit, target_train_fit)
    
    train_preds = regressor.predict(y_train_fit)
    test_preds = regressor.predict(y_test_fit)
    
    train_subset = train_subset.copy()
    test_subset = test_subset.copy()
    train_subset['trial_pred_score'] = train_preds
    train_subset['trial_true_score'] = target_train_fit
    test_subset['trial_pred_score'] = test_preds
    test_subset['trial_true_score'] = target_test_fit

    if len(train_preds) > 1:
        trial_results["trial_mae_train"] = mean_absolute_error(target_train_fit, train_preds)
        trial_results["trial_spearman_train"] = spearmanr(target_train_fit, train_preds)[0]
        trial_results["trial_pearson_train"] = pearsonr(target_train_fit, train_preds)[0]

    if len(test_preds) > 1:
        trial_results["trial_mae_test"] = mean_absolute_error(target_test_fit, test_preds)
        trial_results["trial_spearman_test"] = spearmanr(target_test_fit, test_preds)[0]
        trial_results["trial_pearson_test"] = pearsonr(target_test_fit, test_preds)[0]

    # ------------------------------------------------------------------ #
    # PART B: CLUSTERING ACCURACY (Algorithm on Train -> Predict on Test)
    # ------------------------------------------------------------------ #
    train_subset1 = merged[(merged['split'] == 'train')]
    test_subset1 = merged[(merged['split'] == 'test')]

    if class_label_col in merged.columns:
        # Drop rows where the class label is NaN
        train_clust_subset = train_subset1.dropna(subset=[class_label_col])
        test_clust_subset = test_subset1.dropna(subset=[class_label_col])

        if not train_clust_subset.empty and not test_clust_subset.empty:
            labels_train = train_clust_subset[class_label_col].astype(int).values
            labels_test = test_clust_subset[class_label_col].astype(int).values
            
            y_train_clust = np.stack(train_clust_subset['y_vec'].values)
            y_test_clust = np.stack(test_clust_subset['y_vec'].values)

            # Automatically determine K from training set
            n_clusters = len(np.unique(labels_train))
            
            if n_clusters > 1:
                # Fitted strictly on train embeddings
                if cluster_algo.lower() == 'kmeans':
                    clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
                    raw_train_preds = clusterer.fit_predict(y_train_clust)
                    raw_test_preds = clusterer.predict(y_test_clust)
                    
                elif cluster_algo.lower() == 'spectral':
                    clusterer = SpectralClustering(n_clusters=n_clusters, random_state=42, assign_labels='discretize')
                    raw_train_preds = clusterer.fit_predict(y_train_clust)
                    # SpectralClustering is transductive; use 1-NN to predict test points
                    knn = KNeighborsClassifier(n_neighbors=1)
                    knn.fit(y_train_clust, raw_train_preds)
                    raw_test_preds = knn.predict(y_test_clust)
                    
                elif cluster_algo.lower() == 'hdbscan':
                    if hdbscan is None:
                        raise ImportError("HDBSCAN is not installed. Please install using 'pip install hdbscan'.")
                    # HDBSCAN determines 'k' automatically. 
                    min_size = max(2, len(y_train_clust) // (n_clusters * 2))
                    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_size, prediction_data=True)
                    raw_train_preds = clusterer.fit_predict(y_train_clust)
                    raw_test_preds, _ = hdbscan.approximate_predict(clusterer, y_test_clust)
                else:
                    raise ValueError(f"Unknown clustering algorithm: {cluster_algo}")

                # Hungarian Alignment (Map raw cluster IDs to True Labels using ONLY train labels)
                mapping = align_clusters(labels_train, raw_train_preds)
                train_preds_cluster = np.array([mapping.get(p, p) for p in raw_train_preds])
                test_preds_cluster = np.array([mapping.get(p, p) for p in raw_test_preds])

                # Calculate Train Metrics
                trial_results['cluster_acc_train'] = accuracy_score(labels_train, train_preds_cluster)
                trial_results['cluster_ari_train'] = adjusted_rand_score(labels_train, train_preds_cluster)
                trial_results['cluster_nmi_train'] = normalized_mutual_info_score(labels_train, train_preds_cluster)

                # Calculate Test Metrics
                trial_results['cluster_acc_test'] = accuracy_score(labels_test, test_preds_cluster)
                trial_results['cluster_ari_test'] = adjusted_rand_score(labels_test, raw_test_preds)
                trial_results['cluster_nmi_test'] = normalized_mutual_info_score(labels_test, raw_test_preds)

    
    plot_clustered_pca_3d(y_train_clust, labels_train, raw_train_preds, 
                          y_test_clust, labels_test, raw_test_preds, 
                          save_folder)
    # ------------------------------------------------------------------ #
    # SAVE TO EXCEL
    # ------------------------------------------------------------------ #
    if save_excel:
        reg_file = os.path.join(results_dir, 'trial_evaluation_results.xlsx')
        _append_to_excel(reg_file, method_name, trial_results)

    return trial_results, test_subset


def _append_to_excel(file_path, method_name, results_dict):
    exists = os.path.exists(file_path)
    if exists:
        with pd.ExcelFile(file_path) as xls:
            df = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df['method'] == method_name) | df['method'].str.startswith(method_name + ' run')
        run_count = len(df[matching]) + 1
    else:
        df = pd.DataFrame()
        run_count = 1

    final_method = f"{method_name} run{run_count}" if run_count > 1 else method_name
    
    # Add current time in Date, Hours, Minutes format to the Excel row
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M")
    
    # Ensure Time is added explicitly as a distinct column at the start
    row_dict = {'method': final_method, 'Time': current_time}
    row_dict.update(results_dict)
    new_row = pd.DataFrame([row_dict])
    
    df = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a': writer_kwargs['if_sheet_exists'] = 'replace'
    
    with pd.ExcelWriter(file_path, **writer_kwargs) as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)
 
#
# ------------------------------------------------------------------ #
# Multi-Run Aggregator
# ------------------------------------------------------------------ #
def evaluate_trial_multi_runs(
    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    trial_col='Trial', class_label_col='Label',
    cluster_algo='kmeans',**kwargs
):
    print(f"Starting Trial-Level Evaluation (Regression + {cluster_algo.capitalize()} Clustering) for: {method_name}")
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs*.npz')))
        
    if not run_files:
        print("No output files found.")
        return

    all_metrics = []
    all_trials = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        if 'post_train_feats' not in keys or 'train_osats' not in keys:
            print(f"Skipping {npz_path}: Missing trial-level features.")
            continue
            
        y_train = loaded_data['post_train_feats']
        p_train = loaded_data['train_persons']
        t_train = loaded_data['train_trials']
        osats_train = loaded_data['train_osats']
        
        y_test = loaded_data['post_test_feats']
        p_test = loaded_data['test_persons']
        t_test = loaded_data['test_trials']
        osats_test = loaded_data['test_osats']

        train_data = (y_train, p_train, t_train, osats_train)
        test_data = (y_test, p_test, t_test, osats_test)

        run_save_folder = os.path.join(SAVE_DIR_BASE, f"plots_run{i}")
        
        metrics, test_trials = evaluate_trial_representations(
            method_name, run_save_folder, train_data, test_data, 
            comp_file, comp_cols, results_dir, name_mapping, 
            label_dict, save_excel=False, trial_col=trial_col, 
            class_label_col=class_label_col, cluster_algo=cluster_algo
        )
        
        if not metrics:
            continue
            
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)
        all_trials.append(test_trials)

    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        
        # Calculate Mean and Std
        mean_series = df_all.mean()
        std_series = df_all.std()
        
        print("\n=== Aggregated Results (Mean ± Std) ===")
        formatted_metrics = {}
        
        for col in df_all.columns:
            mean_val = mean_series[col]
            # Safely handle std for single-run cases where std is NaN
            std_val = std_series[col] if not pd.isna(std_series[col]) else 0.0
            
            formatted_str = f"{mean_val:.4f} ± {std_val:.4f}"
            formatted_metrics[col] = formatted_str
            print(f"{col}: {formatted_str}")

        # Overall Spearman correlation across ALL aggregated test trials
        if all_trials:
            tr_all = pd.concat(all_trials)
            if len(tr_all) > 1:
                rho_test, _ = spearmanr(tr_all['trial_pred_score'], tr_all['trial_true_score'])
                formatted_metrics[f"overall_spearman_test"] = f"{rho_test:.4f}"
                print(f"overall_spearman_test: {rho_test:.4f}")
                
        # Save All Combined Formatted Metrics
        _append_to_excel(os.path.join(results_dir, 'trial_evaluation_results.xlsx'), f"{method_name} Mean±Std", formatted_metrics)

        print("\nMean ± Std results saved to Excel.")
        return formatted_metrics
    

# # ------------------------------------------------------------------ #
# def evaluate_trial_representations(
#     method_name, save_folder, train_data, test_data, comp_file, comp_cols,
#     results_dir, name_mapping,
#     label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
#     save_excel=True, trial_col='Trial', class_label_col='Label',
#     cluster_algo='kmeans',save_views=False,save_plots=True
# ):
#     os.makedirs(save_folder, exist_ok=True)
#     trial_results = {}

#     # 1. Unpack outputs (Native Trial-Level Data)
#     y_train, p_train, t_train, osats_train = train_data
#     y_test, p_test, t_test, osats_test = test_data

#     # 2. Build Full DataFrames & Sync with comp_file
#     train_df = pd.DataFrame({'par': p_train, trial_col: t_train, 'y_vec': list(y_train), 'fallback_osats': osats_train})
#     test_df = pd.DataFrame({'par': p_test, trial_col: t_test, 'y_vec': list(y_test), 'fallback_osats': osats_test})

#     train_df['split'] = 'train'
#     test_df['split'] = 'test'
#     temp_df = pd.concat([train_df, test_df], ignore_index=True)
#     temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

#     # Participant mapping for comp_file
#     if 'Participant' in comp_file.columns:
#         norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
#         comp_file['par'] = comp_file['Participant'].apply(
#             lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
#         )

#     # Merge
#     comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
#     merged = temp_df.merge(comp_file, on=['par', trial_col], how='left')

#     # Determine Target Column
#     target_col = comp_cols[0]
    
#     # Fallback to npz OSATS if excel target is missing
#     if target_col not in merged.columns:
#         merged[target_col] = merged['fallback_osats']

#     # ------------------------------------------------------------------ #
#     # PART A: LINEAR PROBING (Trial Feature -> Continuous OSATS)
#     # ------------------------------------------------------------------ #
#     train_subset = merged[(merged['split'] == 'train')].dropna(subset=[target_col])
#     test_subset = merged[(merged['split'] == 'test')].dropna(subset=[target_col])

#     if train_subset.empty or test_subset.empty:
#         print(f"[Warning] Insufficient non-NaN targets for {method_name}. Skipping regression & clustering.")
#         return {}, pd.DataFrame()

#     y_train_fit = np.stack(train_subset['y_vec'].values)
#     target_train_fit = train_subset[target_col].values

#     y_test_fit = np.stack(test_subset['y_vec'].values)
#     target_test_fit = test_subset[target_col].values

#     # Fit RidgeCV (Trained strictly on train data)
#     regressor = RidgeCV(alphas=(10, 100))
#     regressor.fit(y_train_fit, target_train_fit)
    
#     train_preds = regressor.predict(y_train_fit)
#     test_preds = regressor.predict(y_test_fit)
    
#     train_subset = train_subset.copy()
#     test_subset = test_subset.copy()
#     train_subset['trial_pred_score'] = train_preds
#     train_subset['trial_true_score'] = target_train_fit
#     test_subset['trial_pred_score'] = test_preds
#     test_subset['trial_true_score'] = target_test_fit

#     if len(train_preds) > 1:
#         trial_results["trial_mae_train"] = mean_absolute_error(target_train_fit, train_preds)
#         trial_results["trial_spearman_train"] = spearmanr(target_train_fit, train_preds)[0]
#         trial_results["trial_pearson_train"] = pearsonr(target_train_fit, train_preds)[0]

#     if len(test_preds) > 1:
#         trial_results["trial_mae_test"] = mean_absolute_error(target_test_fit, test_preds)
#         trial_results["trial_spearman_test"] = spearmanr(target_test_fit, test_preds)[0]
#         trial_results["trial_pearson_test"] = pearsonr(target_test_fit, test_preds)[0]

#     # ------------------------------------------------------------------ #
#     # PART B: CLUSTERING ACCURACY (Algorithm on Train -> Predict on Test)
#     # ------------------------------------------------------------------ #
#     train_subset1 = merged[(merged['split'] == 'train')]
#     test_subset1 = merged[(merged['split'] == 'test')]

#     if class_label_col in merged.columns:
#         # Drop rows where the class label is NaN
#         train_clust_subset = train_subset1.dropna(subset=[class_label_col])
#         test_clust_subset = test_subset1.dropna(subset=[class_label_col])

#         if not train_clust_subset.empty and not test_clust_subset.empty:
#             labels_train = train_clust_subset[class_label_col].astype(int).values
#             labels_test = test_clust_subset[class_label_col].astype(int).values
            
#             y_train_clust = np.stack(train_clust_subset['y_vec'].values)
#             y_test_clust = np.stack(test_clust_subset['y_vec'].values)

#             # Automatically determine K from training set
#             n_clusters = len(np.unique(labels_train))
            
#             if n_clusters > 1:
#                 # Fitted strictly on train embeddings
#                 if cluster_algo.lower() == 'kmeans':
#                     clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
#                     raw_train_preds = clusterer.fit_predict(y_train_clust)
#                     raw_test_preds = clusterer.predict(y_test_clust)
                    
#                 elif cluster_algo.lower() == 'spectral':
#                     clusterer = SpectralClustering(n_clusters=n_clusters, random_state=42, assign_labels='discretize')
#                     raw_train_preds = clusterer.fit_predict(y_train_clust)
#                     # SpectralClustering is transductive; use 1-NN to predict test points
#                     knn = KNeighborsClassifier(n_neighbors=1)
#                     knn.fit(y_train_clust, raw_train_preds)
#                     raw_test_preds = knn.predict(y_test_clust)
                    
#                 elif cluster_algo.lower() == 'hdbscan':
#                     if hdbscan is None:
#                         raise ImportError("HDBSCAN is not installed. Please install using 'pip install hdbscan'.")
#                     # HDBSCAN determines 'k' automatically. 
#                     min_size = max(2, len(y_train_clust) // (n_clusters * 2))
#                     clusterer = hdbscan.HDBSCAN(min_cluster_size=min_size, prediction_data=True)
#                     raw_train_preds = clusterer.fit_predict(y_train_clust)
#                     raw_test_preds, _ = hdbscan.approximate_predict(clusterer, y_test_clust)
#                 else:
#                     raise ValueError(f"Unknown clustering algorithm: {cluster_algo}")

#                 # Hungarian Alignment (Map raw cluster IDs to True Labels using ONLY train labels)
#                 mapping = align_clusters(labels_train, raw_train_preds)
#                 train_preds_cluster = np.array([mapping.get(p, p) for p in raw_train_preds])
#                 test_preds_cluster = np.array([mapping.get(p, p) for p in raw_test_preds])

#                 # Calculate Train Metrics
#                 trial_results['cluster_acc_train'] = accuracy_score(labels_train, train_preds_cluster)
#                 trial_results['cluster_ari_train'] = adjusted_rand_score(labels_train, train_preds_cluster)
#                 trial_results['cluster_nmi_train'] = normalized_mutual_info_score(labels_train, train_preds_cluster)
#                 trial_results['cluster_silhouette_train'] = silhouette_score(y_train_clust, raw_train_preds) if len(np.unique(raw_train_preds)) > 1 else np.nan

#                 # Calculate Test Metrics
#                 trial_results['cluster_acc_test'] = accuracy_score(labels_test, test_preds_cluster)
#                 trial_results['cluster_ari_test'] = adjusted_rand_score(labels_test, raw_test_preds)
#                 trial_results['cluster_nmi_test'] = normalized_mutual_info_score(labels_test, raw_test_preds)
#                 trial_results['cluster_silhouette_test'] = silhouette_score(y_test_clust, raw_test_preds) if len(np.unique(raw_test_preds)) > 1 else np.nan

#     if save_plots:
#         plot_clustered_pca_3d(y_train_clust, labels_train, raw_train_preds, 
#                             y_test_clust, labels_test, raw_test_preds, 
#                             save_folder,save_extra_views=save_views)
#     # ------------------------------------------------------------------ #
#     # SAVE TO EXCEL
#     # ------------------------------------------------------------------ #
#     if save_excel:
#         reg_file = os.path.join(results_dir, 'trial_evaluation_results.xlsx')
#         _append_to_excel(reg_file, method_name, trial_results)

#     return trial_results, test_subset

# # ------------------------------------------------------------------ #
def evaluate_trial_representations(
    method_name, save_folder, train_data, test_data, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    save_excel=True, trial_col='Trial', class_label_col='Label',
    cluster_algo='kmeans',save_views=False,save_plots=True
):
    os.makedirs(save_folder, exist_ok=True)
    trial_results = {}

    # 1. Unpack outputs (Native Trial-Level Data)
    y_train, p_train, t_train, osats_train = train_data
    y_test, p_test, t_test, osats_test = test_data

    # 2. Build Full DataFrames & Sync with comp_file
    train_df = pd.DataFrame({'par': p_train, trial_col: t_train, 'y_vec': list(y_train), 'fallback_osats': osats_train})
    test_df = pd.DataFrame({'par': p_test, trial_col: t_test, 'y_vec': list(y_test), 'fallback_osats': osats_test})

    train_df['split'] = 'train'
    test_df['split'] = 'test'
    temp_df = pd.concat([train_df, test_df], ignore_index=True)
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

    # Participant mapping for comp_file
    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    # Merge
    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
    temp_df[trial_col] = temp_df[trial_col].astype(comp_file[trial_col].dtype)
    temp_df['par'] = temp_df['par'].str.upper()

    merged = temp_df.merge(comp_file, on=['par', trial_col], how='left')

    # Determine Target Column
    target_col = comp_cols[0]
    
    # Fallback to npz OSATS if excel target is missing
    if target_col not in merged.columns:
        merged[target_col] = merged['fallback_osats']

    # ------------------------------------------------------------------ #
    # PART A: LINEAR PROBING (Trial Feature -> Continuous OSATS)
    # ------------------------------------------------------------------ #
    train_subset = merged[(merged['split'] == 'train')].dropna(subset=[target_col])
    test_subset = merged[(merged['split'] == 'test')].dropna(subset=[target_col])

    if train_subset.empty or test_subset.empty:
        print(f"[Warning] Insufficient non-NaN targets for {method_name}. Skipping regression & clustering.")
        return {}, pd.DataFrame()

    y_train_fit = np.stack(train_subset['y_vec'].values)
    target_train_fit = train_subset[target_col].values

    y_test_fit = np.stack(test_subset['y_vec'].values)
    target_test_fit = test_subset[target_col].values

    # Fit RidgeCV (Trained strictly on train data)
    regressor = RidgeCV(alphas=(10,100))
    regressor.fit(y_train_fit, target_train_fit)
    
    train_preds = regressor.predict(y_train_fit)
    test_preds = regressor.predict(y_test_fit)
    
    train_subset = train_subset.copy()
    test_subset = test_subset.copy()
    train_subset['trial_pred_score'] = train_preds
    train_subset['trial_true_score'] = target_train_fit
    test_subset['trial_pred_score'] = test_preds
    test_subset['trial_true_score'] = target_test_fit

    if len(train_preds) > 1:
        trial_results["trial_mae_train"] = mean_absolute_error(target_train_fit, train_preds)
        trial_results["trial_spearman_train"] = spearmanr(target_train_fit, train_preds)[0]
        trial_results["trial_pearson_train"] = pearsonr(target_train_fit, train_preds)[0]

    if len(test_preds) > 1:
        trial_results["trial_mae_test"] = mean_absolute_error(target_test_fit, test_preds)
        trial_results["trial_spearman_test"] = spearmanr(target_test_fit, test_preds)[0]
        trial_results["trial_pearson_test"] = pearsonr(target_test_fit, test_preds)[0]

    # ------------------------------------------------------------------ #
    # PART B: CLUSTERING ACCURACY (Algorithm on Train -> Predict on Test)
    # ------------------------------------------------------------------ #
    train_subset1 = merged[(merged['split'] == 'train')]
    test_subset1 = merged[(merged['split'] == 'test')]

    if class_label_col in merged.columns:
        # Drop rows where the class label is NaN
        train_clust_subset = train_subset1.dropna(subset=[class_label_col])
        test_clust_subset = test_subset1.dropna(subset=[class_label_col])

        if not train_clust_subset.empty and not test_clust_subset.empty:
            labels_train = train_clust_subset[class_label_col].astype(int).values
            labels_test = test_clust_subset[class_label_col].astype(int).values
            
            y_train_clust = np.stack(train_clust_subset['y_vec'].values)
            y_test_clust = np.stack(test_clust_subset['y_vec'].values)

            # Automatically determine K from training set
            n_clusters = len(np.unique(labels_train))
            
            if n_clusters > 1:
                # Fitted strictly on train embeddings
                if cluster_algo.lower() == 'kmeans':
                    clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
                    raw_train_preds = clusterer.fit_predict(y_train_clust)
                    raw_test_preds = clusterer.predict(y_test_clust)
                    
                elif cluster_algo.lower() == 'spectral':
                    clusterer = SpectralClustering(n_clusters=n_clusters, random_state=42, assign_labels='discretize')
                    raw_train_preds = clusterer.fit_predict(y_train_clust)
                    # SpectralClustering is transductive; use 1-NN to predict test points
                    knn = KNeighborsClassifier(n_neighbors=1)
                    knn.fit(y_train_clust, raw_train_preds)
                    raw_test_preds = knn.predict(y_test_clust)
                    
                elif cluster_algo.lower() == 'hdbscan':
                    if hdbscan is None:
                        raise ImportError("HDBSCAN is not installed. Please install using 'pip install hdbscan'.")
                    # HDBSCAN determines 'k' automatically. 
                    min_size = max(2, len(y_train_clust) // (n_clusters * 2))
                    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_size, prediction_data=True)
                    raw_train_preds = clusterer.fit_predict(y_train_clust)
                    raw_test_preds, _ = hdbscan.approximate_predict(clusterer, y_test_clust)
                else:
                    raise ValueError(f"Unknown clustering algorithm: {cluster_algo}")

                # Hungarian Alignment (Map raw cluster IDs to True Labels using ONLY train labels)
                mapping = align_clusters(labels_train, raw_train_preds)
                train_preds_cluster = np.array([mapping.get(p, p) for p in raw_train_preds])
                test_preds_cluster = np.array([mapping.get(p, p) for p in raw_test_preds])

                # Calculate Train Metrics
                trial_results['cluster_acc_train'] = accuracy_score(labels_train, train_preds_cluster)
                trial_results['cluster_ari_train'] = adjusted_rand_score(labels_train, train_preds_cluster)
                trial_results['cluster_nmi_train'] = normalized_mutual_info_score(labels_train, train_preds_cluster)
                trial_results['cluster_silhouette_train'] = silhouette_score(y_train_clust, raw_train_preds) if len(np.unique(raw_train_preds)) > 1 else np.nan

                # Calculate Test Metrics
                trial_results['cluster_acc_test'] = accuracy_score(labels_test, test_preds_cluster)
                trial_results['cluster_ari_test'] = adjusted_rand_score(labels_test, raw_test_preds)
                trial_results['cluster_nmi_test'] = normalized_mutual_info_score(labels_test, raw_test_preds)
                trial_results['cluster_silhouette_test'] = silhouette_score(y_test_clust, raw_test_preds) if len(np.unique(raw_test_preds)) > 1 else np.nan

                # -------------------------------------------------------------- #
                # Calculate N/E (Novice vs Expert, 0 and 2) Subset Metrics
                # -------------------------------------------------------------- #
                # Train N/E Masks
                train_ne_mask = (labels_train == 0) | (labels_train == 2)
                if np.any(train_ne_mask):
                    trial_results['cluster_ne_acc_train'] = accuracy_score(labels_train[train_ne_mask], train_preds_cluster[train_ne_mask])
                    trial_results['cluster_ne_ari_train'] = adjusted_rand_score(labels_train[train_ne_mask], train_preds_cluster[train_ne_mask])
                    trial_results['cluster_ne_nmi_train'] = normalized_mutual_info_score(labels_train[train_ne_mask], train_preds_cluster[train_ne_mask])
                else:
                    trial_results['cluster_ne_acc_train'] = np.nan
                    trial_results['cluster_ne_ari_train'] = np.nan
                    trial_results['cluster_ne_nmi_train'] = np.nan

                # Test N/E Masks
                test_ne_mask = (labels_test == 0) | (labels_test == 2)
                if np.any(test_ne_mask):
                    trial_results['cluster_ne_acc_test'] = accuracy_score(labels_test[test_ne_mask], test_preds_cluster[test_ne_mask])
                    # Note: We use raw_test_preds for ARI/NMI as alignment doesn't matter for these metrics, keeping it consistent with your original test code above
                    trial_results['cluster_ne_ari_test'] = adjusted_rand_score(labels_test[test_ne_mask], raw_test_preds[test_ne_mask])
                    trial_results['cluster_ne_nmi_test'] = normalized_mutual_info_score(labels_test[test_ne_mask], raw_test_preds[test_ne_mask])
                else:
                    trial_results['cluster_ne_acc_test'] = np.nan
                    trial_results['cluster_ne_ari_test'] = np.nan
                    trial_results['cluster_ne_nmi_test'] = np.nan

    if save_plots:
        plot_clustered_pca_3d(y_train_clust, labels_train, raw_train_preds, 
                              y_test_clust, labels_test, raw_test_preds, 
                              save_folder,save_extra_views=save_views)
    # ------------------------------------------------------------------ #
    # SAVE TO EXCEL
    # ------------------------------------------------------------------ #
    if save_excel:
        reg_file = os.path.join(results_dir, 'trial_evaluation_results.xlsx')
        _append_to_excel(reg_file, method_name, trial_results)

    return trial_results, test_subset
 
# ----- ------------------------------------------------------------- #
# Multi-Run Aggregator
# # ------------------------------------------------------------------ #
def evaluate_trial_multi_runs(

    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    trial_col='Trial', class_label_col='Label',
    cluster_algo='kmeans',save_views=False
):
    print(f"Starting Trial-Level Evaluation (Regression + {cluster_algo.capitalize()} Clustering) for: {method_name}")
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs*.npz')))
        
    if not run_files:
        print("No output files found.")
        return

    all_metrics = []
    all_trials = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        if 'post_train_feats' not in keys or 'train_osats' not in keys:
            print(f"Skipping {npz_path}: Missing trial-level features.")
            continue
            
        y_train = loaded_data['post_train_feats']
        p_train = loaded_data['train_persons']
        t_train = loaded_data['train_trials']
        osats_train = loaded_data['train_osats']
        
        y_test = loaded_data['post_test_feats']
        p_test = loaded_data['test_persons']
        t_test = loaded_data['test_trials']
        osats_test = loaded_data['test_osats']

        train_data = (y_train, p_train, t_train, osats_train)
        test_data = (y_test, p_test, t_test, osats_test)

        run_save_folder = os.path.join(SAVE_DIR_BASE, f"plots_run{i}")
        U_p = len(np.unique(p_train))+len(np.unique(p_test))
        save_plots = False
        if i <U_p:
            save_plots = True
        metrics, test_trials = evaluate_trial_representations(
            method_name, run_save_folder, train_data, test_data, 
            comp_file, comp_cols, results_dir, name_mapping, 
            label_dict, save_excel=False, trial_col=trial_col, 
            class_label_col=class_label_col, cluster_algo=cluster_algo,save_views=save_views,save_plots=save_plots
        )
        
        if not metrics:
            continue
            
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)
        all_trials.append(test_trials)

    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        
        # Calculate Mean and Std
        mean_series = df_all.mean()
        std_series = df_all.std()
        
        print("\n=== Aggregated Results (Mean ± Std) ===")
        formatted_metrics = {}
        
        for col in df_all.columns:
            mean_val = mean_series[col]
            # Safely handle std for single-run cases where std is NaN
            std_val = std_series[col] if not pd.isna(std_series[col]) else 0.0
            
            formatted_str = f"{mean_val:.4f} ± {std_val:.4f}"
            formatted_metrics[col] = formatted_str
            print(f"{col}: {formatted_str}")

        # Overall Spearman correlation across ALL aggregated test trials
        if all_trials:
            tr_all = pd.concat(all_trials)
            if len(tr_all) > 1:
                rho_test, _ = spearmanr(tr_all['trial_pred_score'], tr_all['trial_true_score'])
                formatted_metrics[f"overall_spearman_test"] = f"{rho_test:.4f}"
                print(f"overall_spearman_test: {rho_test:.4f}")
                
        # Save All Combined Formatted Metrics
        _append_to_excel(os.path.join(results_dir, 'trial_evaluation_results.xlsx'), f"{method_name} Mean±Std", formatted_metrics)

        print("\nMean ± Std results saved to Excel.")
        return formatted_metrics
 

import os
import copy
import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA

def plot_clustered_pca_3d(y_train_clust, labels_train, raw_train_preds, 
                          y_test_clust, labels_test, raw_test_preds, 
                          save_folder, save_extra_views=False):
    """
    Fits PCA on the clustered latent features and plots them in 3D.
    - Colors represent the True Labels (e.g., Novice, Intermediate, Expert).
    - Marker shapes represent the Predicted Clusters.
    - Filled markers = Train, Border-only markers = Test.
    - Saves 1 interactive HTML and 4 rotated PNG views concurrently for speed.
    """
    # Ensure inputs are numpy arrays
    labels_train = np.array(labels_train)
    raw_train_preds = np.array(raw_train_preds)
    
    has_test = y_test_clust is not None and len(y_test_clust) > 0
    if has_test:
        labels_test = np.array(labels_test)
        raw_test_preds = np.array(raw_test_preds)
        unique_preds = np.unique(np.concatenate([raw_train_preds, raw_test_preds]))
        unique_labels = np.unique(np.concatenate([labels_train, labels_test]))
    else:
        unique_preds = np.unique(raw_train_preds)
        unique_labels = np.unique(labels_train)
    
    if y_train_clust.shape[1] >= 3 and len(raw_train_preds) > 0:
        # Fit PCA on train, transform both
        pca_viz = PCA(n_components=3, random_state=42)
        y_train_pca = pca_viz.fit_transform(y_train_clust)
        
        y_test_pca = pca_viz.transform(y_test_clust) if has_test else None
        
        fig_pca = go.Figure()
        
        # Replaced diamond with triangle-up
        symbols = ['circle', 'square', 'x', 'cross']
        
        label_map = {0: 'Novice', 1: 'Intermediate', 2: 'Expert'}
        # Distinct vibrant colors: Blue, Orange, Green
        color_map = {0: '#1f77b4', 1: '#ff7f0e', 2: '#2ca02c'} 
        
        datasets = [('Train', y_train_pca, labels_train, raw_train_preds)]
        if has_test:
            datasets.append(('Test', y_test_pca, labels_test, raw_test_preds))
            
        # --- 1. Plot Actual Data (Hidden from legend to keep it clean) ---
        for split, y_pca, labels, preds in datasets:
            for p_idx, pred_cluster in enumerate(unique_preds):
                marker_symbol = symbols[p_idx % len(symbols)]
                for true_label in unique_labels:
                    mask = (preds == pred_cluster) & (labels == true_label)
                    if not np.any(mask): continue
                    
                    color = color_map.get(true_label, '#808080')
                    label_name = label_map.get(true_label, f"Label {true_label}")
                    
                    if split == 'Train':
                        # Filled markers: Fully opaque
                        marker_kwargs = dict(
                            size=8, 
                            color=color, 
                            symbol=marker_symbol, 
                            opacity=1.0, 
                            line=dict(color='black', width=0.5)
                        )
                    else:
                        # Semi-transparent markers: Same color but faint, with a clear black border
                        marker_kwargs = dict(
                            size=8, 
                            color=color, 
                            symbol=marker_symbol, 
                            opacity=0.6, 
                            line=dict(color='black', width=1.5) 
                        )
                        
                    hover_text = [f"{split}<br>True Label: {label_name}<br>Pred Cluster: {int(pred_cluster)}"] * np.sum(mask)
                    
                    fig_pca.add_trace(go.Scatter3d(
                        x=y_pca[mask, 0], y=y_pca[mask, 1], z=y_pca[mask, 2],
                        mode='markers',
                        marker=marker_kwargs,
                        text=hover_text,
                        hoverinfo='text',
                        showlegend=False # Rely on dummy traces for a clean organized legend
                    ))
        
        # --- 2. Add Dummy Traces for a Beautifully Organized Legend ---
        
        # A. True Labels (Colors)
        for true_label in unique_labels:
            label_name = label_map.get(true_label, f"Label {true_label}")
            color = color_map.get(true_label, '#808080')
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                name=label_name,
                marker=dict(size=10, color=color, symbol='circle'),
                legendgroup='Labels', 
                legendgrouptitle_text='True Skill Level' if true_label == unique_labels[0] else None
            ))
            
        # B. Predicted Clusters (Shapes)
        for p_idx, pred_cluster in enumerate(unique_preds):
            marker_symbol = symbols[p_idx % len(symbols)]
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                name=f'Cluster {int(pred_cluster)}',
                marker=dict(size=10, color='gray', symbol=marker_symbol),
                legendgroup='Clusters', 
                legendgrouptitle_text='Predicted Clusters' if p_idx == 0 else None
            ))
            
        # C. Dataset Split 
        if has_test:
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                name='Train (Solid)',
                marker=dict(size=10, color='gray', symbol='circle', opacity=1.0, line=dict(color='black', width=0.5)),
                legendgroup='Splits', legendgrouptitle_text='Dataset Split'
            ))
            fig_pca.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode='markers',
                name='Test (Semi-Transparent)',
                marker=dict(size=10, color='gray', symbol='circle', opacity=0.6, line=dict(color='black', width=1.5)),
                legendgroup='Splits'
            ))
        
        fig_pca.update_layout(
            title='Train & Test PCA (Color: Skill, Shape: Cluster, Fill: Split)', 
            scene=dict(xaxis_title='PC 1', yaxis_title='PC 2', zaxis_title='PC 3'),
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        
        os.makedirs(save_folder, exist_ok=True)
        
        # --- 3. Save Single HTML ---
        # Set a default isometric view for the HTML
        fig_pca.update_layout(scene_camera=dict(eye=dict(x=1.5, y=1.5, z=1.5)))
        html_path = os.path.join(save_folder, 'pca_clusters.html')
        fig_pca.write_html(html_path)
        print(f"Saved interactive 3D PCA plot to {html_path}")
        
        # --- 4. Save 4 Rotated PNGs (Conditional & Sequential) ---
        if save_extra_views:
            radius = 1.8
            height = 1.2
            print("Generating 4 rotated static views...")
            
            # 4 distinct angles starting at 60 degrees, incrementing by 90
            angles = [60, 150, 240, 330]
            
            # Save sequentially using the same figure to avoid thread/copy bugs
            for angle_deg in angles:
                theta = np.radians(angle_deg)
                new_eye = dict(
                    x = radius * np.cos(theta),
                    y = radius * np.sin(theta),
                    z = height
                )
                fig_pca.update_layout(scene_camera=dict(eye=new_eye))
                
                png_path = os.path.join(save_folder, f'pca_view_{angle_deg}_deg.png')
                # Fixed high-resolution output
                fig_pca.write_image(png_path, width=1920, height=880) 
                print(f"  -> Saved: {os.path.basename(png_path)}")
                
            print("All files saved successfully.")
 


import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.metrics.cluster import adjusted_rand_score, normalized_mutual_info_score
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import RidgeCV
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error


def evaluate_window_representations(
    method_name, save_folder, train_data, test_data, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    save_excel=True, trial_col='Trial', class_label_col='Label',
    cluster_algo='kmeans'
):
    os.makedirs(save_folder, exist_ok=True)
    trial_results = {}

    # 1. Unpack outputs (Window-Level Features & Trial-Level Metadata)
    y_win_train, p_train, t_train, osats_train, l_train = train_data
    y_win_test, p_test, t_test, osats_test, l_test = test_data

    # 2. Build Full DataFrames & Sync with comp_file
    train_dict = {'par': p_train, trial_col: t_train, 'y_windows': list(y_win_train), 'fallback_osats': osats_train}
    test_dict = {'par': p_test, trial_col: t_test, 'y_windows': list(y_win_test), 'fallback_osats': osats_test}
    
    if l_train is not None and l_test is not None:
        train_dict[class_label_col] = l_train
        test_dict[class_label_col] = l_test

    train_df = pd.DataFrame(train_dict)
    test_df = pd.DataFrame(test_dict)

    train_df['split'] = 'train'
    test_df['split'] = 'test'
    temp_df = pd.concat([train_df, test_df], ignore_index=True)
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False)

    # Participant mapping for comp_file
    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    # Merge dataset with excel sheet
    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
    merged = temp_df.merge(comp_file, on=['par', trial_col], how='left')

    # Determine Target Column
    target_col = comp_cols[0]
    
    # Fallback to npz OSATS if excel target is missing
    if target_col not in merged.columns:
        merged[target_col] = merged['fallback_osats']

    # ------------------------------------------------------------------ #
    # PART A: LINEAR PROBING (Window Feature -> OSATS -> Trial Aggregation)
    # ------------------------------------------------------------------ #
    train_subset = merged[(merged['split'] == 'train')].dropna(subset=[target_col]).copy()
    test_subset = merged[(merged['split'] == 'test')].dropna(subset=[target_col]).copy()

    if train_subset.empty or test_subset.empty:
        print(f"[Warning] Insufficient non-NaN targets for {method_name}. Skipping regression & clustering.")
        return {}, pd.DataFrame()

    # Track how many windows belong to each trial so we can split them later
    train_lens = [len(w) for w in train_subset['y_windows']]
    test_lens = [len(w) for w in test_subset['y_windows']]

    # Stack windows into 2D matrices and replicate the trial target for each window
    X_train_fit = np.vstack(train_subset['y_windows'].values)
    y_train_fit = np.repeat(train_subset[target_col].values, train_lens)

    X_test_fit = np.vstack(test_subset['y_windows'].values)
    y_test_fit = np.repeat(test_subset[target_col].values, test_lens)

    # Fit RidgeCV directly on the Individual Windows
    regressor = RidgeCV(alphas=(10, 100))
    regressor.fit(X_train_fit, y_train_fit)
    
    # Predict OSATS score for every individual window
    train_win_preds = regressor.predict(X_train_fit)
    test_win_preds = regressor.predict(X_test_fit)
    
    # Trial Aggregation (Mean Pooling of Window Predictions)
    train_preds_split = np.split(train_win_preds, np.cumsum(train_lens)[:-1])
    test_preds_split = np.split(test_win_preds, np.cumsum(test_lens)[:-1])
    
    train_subset['trial_pred_score'] = [np.mean(p) for p in train_preds_split]
    train_subset['trial_true_score'] = train_subset[target_col]
    test_subset['trial_pred_score'] = [np.mean(p) for p in test_preds_split]
    test_subset['trial_true_score'] = test_subset[target_col]

    # Calculate Regression Metrics
    if len(train_subset) > 1:
        trial_results["trial_mae_train"] = mean_absolute_error(train_subset['trial_true_score'], train_subset['trial_pred_score'])
        trial_results["trial_spearman_train"] = spearmanr(train_subset['trial_true_score'], train_subset['trial_pred_score'])[0]
        trial_results["trial_pearson_train"] = pearsonr(train_subset['trial_true_score'], train_subset['trial_pred_score'])[0]

    if len(test_subset) > 1:
        trial_results["trial_mae_test"] = mean_absolute_error(test_subset['trial_true_score'], test_subset['trial_pred_score'])
        trial_results["trial_spearman_test"] = spearmanr(test_subset['trial_true_score'], test_subset['trial_pred_score'])[0]
        trial_results["trial_pearson_test"] = pearsonr(test_subset['trial_true_score'], test_subset['trial_pred_score'])[0]

    # ------------------------------------------------------------------ #
    # PART B: CLUSTERING ACCURACY (Window Clustering -> Majority Vote Trial)
    # ------------------------------------------------------------------ #
    train_subset1 = merged[(merged['split'] == 'train')]
    test_subset1 = merged[(merged['split'] == 'test')]

    if class_label_col in merged.columns:
        train_clust_subset = train_subset1.dropna(subset=[class_label_col]).copy()
        test_clust_subset = test_subset1.dropna(subset=[class_label_col]).copy()

        if not train_clust_subset.empty and not test_clust_subset.empty:
            labels_train = train_clust_subset[class_label_col].astype(int).values
            labels_test = test_clust_subset[class_label_col].astype(int).values
            
            # Stack Windows for Clustering
            X_clust_train = np.vstack(train_clust_subset['y_windows'].values)
            X_clust_test = np.vstack(test_clust_subset['y_windows'].values)
            
            c_train_lens = [len(w) for w in train_clust_subset['y_windows']]
            c_test_lens = [len(w) for w in test_clust_subset['y_windows']]

            n_clusters = len(np.unique(labels_train))
            
            if n_clusters > 1:
                # 1. Cluster at the Window Level
                if cluster_algo.lower() == 'kmeans':
                    clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
                    raw_train_win_preds = clusterer.fit_predict(X_clust_train)
                    raw_test_win_preds = clusterer.predict(X_clust_test)
                elif cluster_algo.lower() == 'spectral':
                    clusterer = SpectralClustering(n_clusters=n_clusters, random_state=42, assign_labels='discretize')
                    raw_train_win_preds = clusterer.fit_predict(X_clust_train)
                    knn = KNeighborsClassifier(n_neighbors=1)
                    knn.fit(X_clust_train, raw_train_win_preds)
                    raw_test_win_preds = knn.predict(X_clust_test)
                else:
                    raise ValueError(f"Unknown clustering algorithm: {cluster_algo}")

                # 2. Trial Aggregation (Majority Vote / Mode of window clusters)
                train_win_split = np.split(raw_train_win_preds, np.cumsum(c_train_lens)[:-1])
                test_win_split = np.split(raw_test_win_preds, np.cumsum(c_test_lens)[:-1])
                
                # Robust extraction of the most frequent cluster ID per trial using np.bincount
                raw_train_preds = np.array([np.bincount(p).argmax() for p in train_win_split])
                raw_test_preds = np.array([np.bincount(p).argmax() for p in test_win_split])

                # 3. Hungarian Alignment (Map raw trial clusters to True Labels)
                # Assumes align_clusters is globally imported or available in your utils
                try:
                    from Utils.utils import align_clusters
                except ImportError:
                    def align_clusters(y_true, y_pred):
                        from scipy.optimize import linear_sum_assignment
                        from sklearn.metrics import confusion_matrix
                        cm = confusion_matrix(y_true, y_pred)
                        row_ind, col_ind = linear_sum_assignment(cm.max() - cm)
                        return {col: row for row, col in zip(row_ind, col_ind)}

                mapping = align_clusters(labels_train, raw_train_preds)
                train_preds_cluster = np.array([mapping.get(p, p) for p in raw_train_preds])
                test_preds_cluster = np.array([mapping.get(p, p) for p in raw_test_preds])

                # Calculate Train Metrics
                trial_results['cluster_acc_train'] = accuracy_score(labels_train, train_preds_cluster)
                trial_results['cluster_ari_train'] = adjusted_rand_score(labels_train, train_preds_cluster)
                trial_results['cluster_nmi_train'] = normalized_mutual_info_score(labels_train, train_preds_cluster)

                # Calculate Test Metrics
                trial_results['cluster_acc_test'] = accuracy_score(labels_test, test_preds_cluster)
                trial_results['cluster_ari_test'] = adjusted_rand_score(labels_test, raw_test_preds)
                trial_results['cluster_nmi_test'] = normalized_mutual_info_score(labels_test, raw_test_preds)

    # ------------------------------------------------------------------ #
    # SAVE TO EXCEL
    # ------------------------------------------------------------------ #
    if save_excel:
        reg_file = os.path.join(results_dir, 'window_evaluation_results.xlsx')
        _append_to_excel(reg_file, method_name, trial_results)

    return trial_results, test_subset

# ------------------------------------------------------------------ #
# Multi-Run Aggregator
# ------------------------------------------------------------------ #
def evaluate_window_multi_runs(
    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    trial_col='Trial', class_label_col='Label',
    cluster_algo='kmeans'
):
    print(f"Starting Window-Level Evaluation (Regression + Majority {cluster_algo.capitalize()} Clustering) for: {method_name}")
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs*.npz')))
        
    if not run_files:
        print("No output files found.")
        return

    all_metrics = []
    all_trials = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        # Ensure we are loading the raw WINDOW feats, not the pre-pooled trial feats
        if 'post_train_window_feats' not in keys or 'train_osats' not in keys:
            print(f"Skipping {npz_path}: Missing window-level features (requires 'post_train_window_feats').")
            continue
            
        y_win_train = loaded_data['post_train_window_feats']
        p_train = loaded_data['train_persons']
        t_train = loaded_data['train_trials']
        osats_train = loaded_data['train_osats']
        l_train = loaded_data['train_labels'] if 'train_labels' in keys else None
        
        y_win_test = loaded_data['post_test_window_feats']
        p_test = loaded_data['test_persons']
        t_test = loaded_data['test_trials']
        osats_test = loaded_data['test_osats']
        l_test = loaded_data['test_labels'] if 'test_labels' in keys else None

        train_data = (y_win_train, p_train, t_train, osats_train, l_train)
        test_data = (y_win_test, p_test, t_test, osats_test, l_test)

        run_save_folder = os.path.join(SAVE_DIR_BASE, f"plots_run{i}")
        
        metrics, test_trials = evaluate_window_representations(
            method_name, run_save_folder, train_data, test_data, 
            comp_file, comp_cols, results_dir, name_mapping, 
            label_dict, save_excel=False, trial_col=trial_col, 
            class_label_col=class_label_col, cluster_algo=cluster_algo
        )
        
        if not metrics:
            continue
            
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)
        all_trials.append(test_trials)

    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        
        # Calculate Mean and Std
        mean_series = df_all.mean()
        std_series = df_all.std()
        
        print("\n=== Aggregated Results (Mean ± Std) ===")
        formatted_metrics = {}
        
        for col in df_all.columns:
            mean_val = mean_series[col]
            std_val = std_series[col] if not pd.isna(std_series[col]) else 0.0
            
            formatted_str = f"{mean_val:.4f} ± {std_val:.4f}"
            formatted_metrics[col] = formatted_str
            print(f"{col}: {formatted_str}")

        # Overall Spearman correlation across ALL aggregated test trials
        if all_trials:
            tr_all = pd.concat(all_trials)
            if len(tr_all) > 1:
                rho_test, _ = spearmanr(tr_all['trial_pred_score'], tr_all['trial_true_score'])
                formatted_metrics[f"overall_spearman_test"] = f"{rho_test:.4f}"
                print(f"overall_spearman_test: {rho_test:.4f}")
                
        # Save All Combined Formatted Metrics to the Window Evaluation Excel Sheet
        _append_to_excel(os.path.join(results_dir, 'window_evaluation_results.xlsx'), f"{method_name} (Win Agg) Mean±Std", formatted_metrics)

        print("\nMean ± Std window-aggregation results saved to Excel.")
        return formatted_metrics

import os
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr, pearsonr
from datetime import datetime

# ------------------------------------------------------------------ #
# Helper Functions
# ------------------------------------------------------------------ #
def _append_to_excel(file_path, method_name, results_dict):
    exists = os.path.exists(file_path)
    if exists:
        with pd.ExcelFile(file_path) as xls:
            df = pd.read_excel(xls, sheet_name='Sheet1')
        matching = (df['method'] == method_name) | df['method'].str.startswith(method_name + ' run')
        run_count = len(df[matching]) + 1
    else:
        df = pd.DataFrame()
        run_count = 1

    final_method = f"{method_name} run{run_count}" if run_count > 1 else method_name
    
    # Add current time in Date, Hours, Minutes format to the Excel row
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M")
    
    # Ensure Time is added explicitly as a distinct column at the start
    row_dict = {'method': final_method, 'Time': current_time}
    row_dict.update(results_dict)
    new_row = pd.DataFrame([row_dict])
    
    df = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    
    mode = 'a' if exists else 'w'
    writer_kwargs = {'engine': 'openpyxl', 'mode': mode}
    if mode == 'a': writer_kwargs['if_sheet_exists'] = 'replace'
    
    with pd.ExcelWriter(file_path, **writer_kwargs) as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)
 

# ------------------------------------------------------------------ #
# Single Run Evaluator
# ------------------------------------------------------------------ #
def evaluate_precomputed_representations(
    method_name, train_data, test_data, comp_file, comp_cols,
    name_mapping, trial_col='Trial'
):
    trial_results = {}

    # 1. Unpack outputs (Native Trial-Level Data with Precomputed Preds)
    p_train, t_train, osats_train, preds_train = train_data
    p_test, t_test, osats_test, preds_test = test_data

    # 2. Build Full DataFrames & Sync with comp_file
    train_df = pd.DataFrame({'par': p_train, trial_col: t_train, 'fallback_osats': osats_train, 'pred_score': preds_train})
    test_df = pd.DataFrame({'par': p_test, trial_col: t_test, 'fallback_osats': osats_test, 'pred_score': preds_test})

    train_df['split'] = 'train'
    test_df['split'] = 'test'
    temp_df = pd.concat([train_df, test_df], ignore_index=True)
    temp_df['par'] = temp_df['par'].str.replace('-', '_', regex=False).str.upper()

    # Participant mapping for comp_file
    if 'Participant' in comp_file.columns:
        norm_map = {"_".join(str(k).split('_')[:2]).lower(): v for k, v in name_mapping.items()}
        comp_file['par'] = comp_file['Participant'].apply(
            lambda x: norm_map.get("_".join(str(x).split('_')[:2]).lower())
        )

    # Merge
    comp_file['par'] = comp_file['par'].astype(temp_df['par'].dtype)
    comp_file[trial_col] = comp_file[trial_col].astype(temp_df[trial_col].dtype)
    merged = temp_df.merge(comp_file, on=['par', trial_col], how='left')

    # Determine Target Column
    target_col = comp_cols[0]
    
    # Fallback to npz OSATS if excel target is missing
    if target_col not in merged.columns:
        merged[target_col] = merged['fallback_osats']

    # ------------------------------------------------------------------ #
    # CONTINUOUS METRICS (No Regression Fitting, Direct Evaluation)
    # ------------------------------------------------------------------ #
    train_subset = merged[(merged['split'] == 'train')].dropna(subset=[target_col, 'pred_score'])
    test_subset = merged[(merged['split'] == 'test')].dropna(subset=[target_col, 'pred_score'])

    if train_subset.empty or test_subset.empty:
        print(f"[Warning] Insufficient valid targets/preds for {method_name}. Skipping metrics.")
        return {}, pd.DataFrame()

    target_train_fit = train_subset[target_col].values
    train_preds = train_subset['pred_score'].values

    target_test_fit = test_subset[target_col].values
    test_preds = test_subset['pred_score'].values

    # Clean copies for overall tracking
    train_subset = train_subset.copy()
    test_subset = test_subset.copy()
    train_subset['trial_pred_score'] = train_preds
    train_subset['trial_true_score'] = target_train_fit
    test_subset['trial_pred_score'] = test_preds
    test_subset['trial_true_score'] = target_test_fit

    if len(train_preds) > 1:
        trial_results["trial_mae_train"] = mean_absolute_error(target_train_fit, train_preds)
        trial_results["trial_spearman_train"] = spearmanr(target_train_fit, train_preds)[0]
        trial_results["trial_pearson_train"] = pearsonr(target_train_fit, train_preds)[0]

    if len(test_preds) > 1:
        trial_results["trial_mae_test"] = mean_absolute_error(target_test_fit, test_preds)
        trial_results["trial_spearman_test"] = spearmanr(target_test_fit, test_preds)[0]
        trial_results["trial_pearson_test"] = pearsonr(target_test_fit, test_preds)[0]

    return trial_results, test_subset


# ------------------------------------------------------------------ #
# Multi-Run Aggregator (Arguments exactly match previous signature)
# ------------------------------------------------------------------ #
def evaluate_precomputed_multi_runs(
    method_name, save_path, comp_file, comp_cols,
    results_dir, name_mapping,
    label_dict={0: 'Baseline', 1: 'Test1', 2: 'Test2'},
    trial_col='Trial', class_label_col='Label',
    cluster_algo='kmeans', **kwargs
):
    """
    Main entry point. Kept exact argument signature to prevent crashes,
    but bypasses clustering/regression entirely.
    """
    print(f"Starting Trial-Level Evaluation (Precomputed Regression Metrics) for: {method_name}")
    SAVE_DIR_BASE = os.path.join(save_path, method_name)
    
    run_files = sorted(glob.glob(os.path.join(SAVE_DIR_BASE, '*_outputs*.npz')))
        
    if not run_files:
        print("No output files found.")
        return

    all_metrics = []
    all_trials = []

    for i, npz_path in enumerate(run_files):
        print(f"Processing Run {i+1}/{len(run_files)}: {os.path.basename(npz_path)}")
        loaded_data = np.load(npz_path, allow_pickle=True)
        keys = loaded_data.files
        
        # Verify required keys exist (Specifically the precomputed ones)
        if 'core_train_preds' not in keys or 'core_test_preds' not in keys:
            print(f"Skipping {npz_path}: Missing 'core_train_preds' or 'core_test_preds'.")
            continue
            
        p_train = loaded_data['train_persons']
        t_train = loaded_data['train_trials']
        osats_train = loaded_data['train_osats']
        preds_train = loaded_data['core_train_preds']
        
        p_test = loaded_data['test_persons']
        t_test = loaded_data['test_trials']
        osats_test = loaded_data['test_osats']
        preds_test = loaded_data['core_test_preds']

        train_data = (p_train, t_train, osats_train, preds_train)
        test_data = (p_test, t_test, osats_test, preds_test)

        metrics, test_trials = evaluate_precomputed_representations(
            method_name=method_name, 
            train_data=train_data, 
            test_data=test_data, 
            comp_file=comp_file, 
            comp_cols=comp_cols, 
            name_mapping=name_mapping, 
            trial_col=trial_col
        )
        
        if not metrics:
            continue
            
        # Store metrics and individual trial results for single run
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
        all_metrics.append(numeric_metrics)
        all_trials.append(test_trials)
        
        # Save individual run metrics to Excel (Optional, matches old behavior if desired)
        # _append_to_excel(os.path.join(results_dir, 'trial_evaluation_results.xlsx'), f"{method_name} run{i+1}", numeric_metrics)

    # ------------------------------------------------------------------ #
    # Aggregate and Save Final Metrics
    # ------------------------------------------------------------------ #
    if all_metrics:
        df_all = pd.DataFrame(all_metrics)
        
        # Calculate Mean and Std
        mean_series = df_all.mean()
        std_series = df_all.std()
        
        print("\n=== Aggregated Results (Mean ± Std) ===")
        formatted_metrics = {}
        
        for col in df_all.columns:
            mean_val = mean_series[col]
            # Safely handle std for single-run cases where std is NaN
            std_val = std_series[col] if not pd.isna(std_series[col]) else 0.0
            
            formatted_str = f"{mean_val:.4f} ± {std_val:.4f}"
            formatted_metrics[col] = formatted_str
            print(f"{col}: {formatted_str}")

        # Overall Spearman correlation across ALL aggregated test trials (Crucial Metric)
        if all_trials:
            tr_all = pd.concat(all_trials)
            if len(tr_all) > 1:
                rho_test, _ = spearmanr(tr_all['trial_pred_score'], tr_all['trial_true_score'])
                formatted_metrics["overall_spearman_test"] = f"{rho_test:.4f}"
                print(f"overall_spearman_test: {rho_test:.4f}")
                
        # Save All Combined Formatted Metrics to Excel
        excel_path = os.path.join(results_dir, 'trial_regression_eval.xlsx')
        _append_to_excel(excel_path, f"{method_name} Mean±Std", formatted_metrics)

        print("\nMean ± Std results saved to Excel.")
        return formatted_metrics
    







