import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", category=UserWarning, module="asset.symbol")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=1, help='input batch size')
    parser.add_argument('--nepoch', type=int, default=2000, help='number of epochs to train for')
    parser.add_argument('--conf', type=str, required=True, help='Config file, e.g. confs/embedder_conf_var/FFB/dtu_fixed_cameras.conf')
    parser.add_argument('--expname', type=str, default='')
    parser.add_argument('--data_dir', type=str, default=None, help='A scene folder with image/, mask/ and cameras.npz, used instead of --scan_id.')
    parser.add_argument('--gpu', type=str, default='auto', help="'auto' picks the best NVIDIA or AMD GPU and falls back to the CPU. Or a GPU index, or 'cpu'.")
    parser.add_argument('--is_continue', default=False, action="store_true", help='If set, indicates continuing from a previous run.')
    parser.add_argument('--timestamp', default='latest', type=str, help='The timestamp of the run to be used in case of continuing from a previous run.')
    parser.add_argument('--checkpoint', default='latest',type=str,help='The checkpoint epoch number of the run to be used in case of continuing from a previous run.')
    parser.add_argument('--train_cameras', default=False, action="store_true", help='If set, optimizing also camera location.')
    parser.add_argument('--scan_id', type=int, default=-1, help='If set, taken to be the scan id.')
    parser.add_argument('--validation_slope_print', default=False, action='store_true',help='If set, prints the slope of the validation loss.')
    parser.add_argument('--calc_image_similarity', default=False, action='store_true', help='If set, calculates image similarity metrics during training.')
    parser.add_argument('--realtime', default=False, action='store_true', help='Enable real-time rendering.')
    opt = parser.parse_args()

    from training.idr_train import IDRTrainRunner

    trainrunner = IDRTrainRunner(conf=opt.conf,
                                 batch_size=opt.batch_size,
                                 nepochs=opt.nepoch,
                                 expname=opt.expname,
                                 gpu_index=opt.gpu,
                                 exps_folder_name='exps',
                                 is_continue=opt.is_continue,
                                 timestamp=opt.timestamp,
                                 checkpoint=opt.checkpoint,
                                 scan_id=opt.scan_id,
                                 data_dir=opt.data_dir,
                                 train_cameras=opt.train_cameras,
                                 validation_slope_print=opt.validation_slope_print,
                                 calc_image_similarity=opt.calc_image_similarity)

    # Apply real-time patch if requested
    if opt.realtime:
        try:
            from realtime.patches import patch_idr_trainer
            trainrunner = patch_idr_trainer(trainrunner, enable_realtime=True)
            print("[OK] Real-time rendering enabled!")
        except ImportError:
            print("[WARNING] Real-time package not available. Running normal training.")
        except Exception as e:
            print(f"[WARNING] Real-time patch failed: {e}. Running normal training.")

    trainrunner.run()
