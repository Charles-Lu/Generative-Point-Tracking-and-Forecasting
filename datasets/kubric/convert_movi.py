import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import tensorflow.compat.v1 as tf
import tensorflow_datasets as tfds
from tqdm import tqdm
from dataset import track_points
import argparse
import time

import multiprocessing as mp
import queue
tf.logging.set_verbosity(tf.logging.ERROR)
mp.set_start_method('spawn', force=True)  # avoid tf hang

def generate_one_sample(sample, tracks_to_sample, sampling_stride, max_seg_id, max_sampled_frac, i, output_dir):
    print("Process ID:", mp.current_process().pid, "<- Sample ID:", i)
    shp = sample['video'].shape.as_list()
    if any([s % sampling_stride != 0 for s in shp[:-1]]):
        raise ValueError('All video dims must be a multiple of sampling_stride.')

    crop_window = tf.constant([0, 0, shp[1], shp[2]],
                              dtype=tf.int32,
                              shape=[4])

    output = track_points(
        sample['object_coordinates'], sample['depth'],
        sample['metadata']['depth_range'], sample['segmentations'],
        sample['normal'],
        sample['instances']['bboxes_3d'], sample['instances']['quaternions'],
        sample['camera']['focal_length'],
        sample['camera']['positions'], sample['camera']['quaternions'],
        sample['camera']['sensor_width'], window=crop_window, tracks_to_sample=tracks_to_sample,
        sampling_stride=sampling_stride, max_seg_id=max_seg_id,
        max_sampled_frac=max_sampled_frac,
    )

    sample = tfds.as_numpy(sample)
    output = tfds.as_numpy(output)

    np.savez(os.path.join(output_dir, '%05d.npz' % i),
             video=sample['video'],
             segmentations=sample['segmentations'],
             coords_2d=output['image_coords'],
             visibility=~output['image_occ'],
             )

def do_job(samples_queue):
    while True:
        try:
            task = samples_queue.get(timeout=180)
        except queue.Empty:
            print("Process ID:", mp.current_process().pid, "no job received in 180 seconds. Exiting.")
            return
        generate_one_sample(*task)


def convert_split(
        dataset_name,
        input_dir,
        output_dir,
        split='train',
        tracks_to_sample=256,
        sampling_stride=4,
        max_seg_id=25,
        max_sampled_frac=0.1,
        num_processes=8
):
    """Convert one split of a MOVi TFDS dataset into one NPZ file per clip.

        Args:
          split: Which split to construct from Kubric.  Can be 'train' or
            'validation'.
          tracks_to_sample: Int. Total number of tracks to sample per video.
          sampling_stride: Int. For efficiency, query points are sampled from a
            random grid of this stride.
          max_seg_id: Int. The maxium segment id in the video.  Note the size of
            the to graph is proportional to this number, so prefer small values.
          max_sampled_frac: Float. The maximum fraction of points to sample from each
            object, out of all points that lie on the sampling grid.
          num_processes: Int. Number of processes to use for parallel processing.
        """

    dataset = tfds.load(
        dataset_name + '/256x256',
        data_dir=input_dir,
        shuffle_files=False)

    dataset = dataset[split]

    samples_queue = mp.Manager().Queue()
    processes = []

    for w in range(num_processes):
        p = mp.Process(target=do_job, args=(samples_queue,))
        processes.append(p)
        p.start()
        print("Process", w, "started")

    dataset_size = 9750 if split == 'train' else 250
    for i, sample in enumerate(tqdm(dataset, total=dataset_size)):
        samples_queue.put((sample, tracks_to_sample, sampling_stride, max_seg_id, max_sampled_frac, i, output_dir))
        while samples_queue.qsize() > 100:
            time.sleep(5)  # prevent memory from exploding

    for i, p in enumerate(processes):
        p.join()
        print("Process", i, "joined")


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_dir",
        default="",
        type=str)

    parser.add_argument(
        "--dataset",
        default="movi_a",
        type=str,
    )

    parser.add_argument(
        "--split",
        default="train",
        type=str,
        choices=["train", "validation"],
    )

    parser.add_argument(
        "--num_processes",
        default=8,
        type=int,
    )

    args = parser.parse_args()

    input_dir = os.path.join(args.data_dir, "kubric_tfds")
    output_dir = os.path.join(args.data_dir, "kubric", args.dataset, args.split)
    os.makedirs(output_dir, exist_ok=True)
    print("Input from:", input_dir, "\nOutput to:", output_dir)

    convert_split(
        dataset_name=args.dataset,
        input_dir=input_dir,
        output_dir=output_dir,
        split=args.split,
        tracks_to_sample=32768,
        sampling_stride=2,
        max_seg_id=50,
        max_sampled_frac=1.0,
        num_processes=args.num_processes
    )
