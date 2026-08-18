# coding: utf-8
import os
import shutil
import queue
import torch
import time
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from aligned_pose_viz import save_aligned_poses_all
from torch import Tensor
from batch import Batch
from torchtext.data import Dataset
from helpers import load_config, set_seed, load_checkpoint, log_cfg, make_model_dir, make_logger, ConfigurationError, \
    get_latest_checkpoint, symlink_update
from data import load_data, make_data_iter
from model import build_model, Model
from torch.utils.tensorboard import SummaryWriter
from constants import TARGET_PAD
from loss import Loss
from builders import build_gradient_clipper, build_optimizer, build_scheduler
from plot_videos import plot_video, alter_DTW_timing
from prediction import validate_on_data


class TrainManager:

    def __init__(self, model: Model, config: dict, test=False):
        self.config = config

        train_config = config["training"]
        model_dir = train_config["model_dir"]

        # If model continue, continues model from the latest checkpoint
        model_continue = train_config.get("continue", True)

        # If the directory has not been created, can't continue from anything
        if not os.path.isdir(model_dir):
            model_continue = False
        if test:
            model_continue = True

        # files for logging and storing
        self.model_dir = make_model_dir(train_config["model_dir"],
                                        overwrite=train_config.get("overwrite", False),
                                        model_continue=model_continue)

        # Build logger
        self.logger = make_logger(model_dir=self.model_dir)
        self.logging_freq = train_config.get("logging_freq", 100)
        # Build validation files
        self.valid_report_file = "{}/validations.txt".format(self.model_dir)
        self.tb_writer = SummaryWriter(log_dir=self.model_dir + "/tensorboard/")

        # model
        self.model = model
        self.pad_index = self.model.pad_index
        self.bos_index = self.model.bos_index
        self._log_parameters_list()
        self.target_pad = TARGET_PAD

        # New loss - depending on config
        self.loss = Loss(cfg=config, target_pad=self.target_pad)

        # normal
        self.normalization = "batch"

        # optimization
        self.learning_rate_min = train_config.get("learning_rate_min", 1.0e-8)
        self.clip_grad_fun = build_gradient_clipper(config=train_config)
        self.optimizer = build_optimizer(config=train_config, parameters=model.parameters())

        # validation & early stopping
        self.validation_freq = train_config.get("validation_freq", 1000)
        self.ckpt_best_queue = queue.Queue(maxsize=train_config.get("keep_last_ckpts", 1))
        self.ckpt_queue = queue.Queue(maxsize=1)

        # TODO - Include Back Translation
        self.eval_metric = train_config.get("eval_metric", "dtw").lower()
        if self.eval_metric not in ['bleu', 'chrf', "dtw"]:
            raise ConfigurationError("Invalid setting for 'eval_metric', "
                                     "valid options: 'bleu', 'chrf', 'DTW'")
        self.early_stopping_metric = train_config.get("early_stopping_metric",
                                                      "eval_metric")

        # if we schedule after BLEU/chrf, we want to maximize it, else minimize
        # early_stopping_metric decides on how to find the early stopping point:
        # ckpts are written when there's a new high/low score for this metric
        if self.early_stopping_metric in ["loss", "dtw"]:
            self.minimize_metric = True
        else:
            raise ConfigurationError("Invalid setting for 'early_stopping_metric', "
                                     "valid options: 'loss', 'dtw',.")

        # learning rate scheduling
        self.scheduler, self.scheduler_step_at = build_scheduler(
            config=train_config,
            scheduler_mode="min" if self.minimize_metric else "max",
            optimizer=self.optimizer,
            hidden_size=config["model"]["encoder"]["hidden_size"])

        # data & batch handling
        self.level = "word"
        self.shuffle = train_config.get("shuffle", True)
        self.epochs = train_config["epochs"]
        self.batch_size = train_config["batch_size"]
        self.batch_type = "sentence"
        self.eval_batch_size = train_config.get("eval_batch_size", self.batch_size)
        self.eval_batch_type = train_config.get("eval_batch_type", self.batch_type)
        self.batch_multiplier = train_config.get("batch_multiplier", 1)

        # generation
        self.max_output_length = train_config.get("max_output_length", None)

        # CPU / GPU
        self.use_cuda = train_config["use_cuda"]
        if self.use_cuda:
            self.model.cuda()
            self.loss.cuda()

        # initialize training statistics
        self.steps = 0
        # stop training if this flag is True by reaching learning rate minimum
        self.stop = False
        self.total_tokens = 0
        self.best_ckpt_iteration = 0
        # initial values for best scores
        self.best_ckpt_score = np.inf if self.minimize_metric else -np.inf
        # comparison function for scores
        self.is_best = lambda score: score < self.best_ckpt_score \
            if self.minimize_metric else score > self.best_ckpt_score

        #  NEW: track losses & scores for plotting
        self.train_losses = []
        self.valid_losses = []
        self.valid_scores = []
        self.steps_list = []

        ## Checkpoint restart
        # If continuing
        if model_continue:
            # Get the latest checkpoint
            ckpt = get_latest_checkpoint(model_dir)
            if ckpt is None:
                self.logger.info("Can't find checkpoint in directory %s", ckpt)
            else:
                self.logger.info("Continuing model from %s", ckpt)
                self.init_from_checkpoint(ckpt)

        # Skip frames
        self.skip_frames = config["data"].get("skip_frames", 1)

    def plot_training_curves(self):
        save_path = os.path.join(self.model_dir, "training_curves.png")

        if not self.train_losses:
            self.logger.warning("No training losses recorded. Skipping curve plot.")
            return

        plt.figure(figsize=(10, 6))

        # Training loss (already stored as floats)
        plt.plot(self.steps_list, self.train_losses, label="Train Loss", alpha=0.7)

        # Validation loss
        if self.valid_losses:
            val_steps = np.linspace(0, self.steps_list[-1], len(self.valid_losses))
            val_losses = [float(v) if torch.is_tensor(v) else v for v in self.valid_losses]
            plt.plot(val_steps, val_losses, label="Validation Loss", alpha=0.9)

        # Validation score
        if self.valid_scores:
            val_steps = np.linspace(0, self.steps_list[-1], len(self.valid_scores))
            val_scores = [float(s) if torch.is_tensor(s) else s for s in self.valid_scores]
            plt.plot(val_steps, val_scores,
                     label=f"Validation {self.eval_metric.upper()}", alpha=0.9)

        plt.xlabel("Steps")
        plt.ylabel("Loss / Score")
        plt.title("Training & Validation Curves")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

        self.logger.info(f"Training curves saved at {save_path}")

    # Train and validate
    # Save a checkpoint
    def _save_checkpoint(self, type="every") -> None:
        # Define model path
        model_path = "{}/{}_{}.ckpt".format(self.model_dir, self.steps, type)
        # Define State
        state = {
            "steps": self.steps,
            "total_tokens": self.total_tokens,
            "best_ckpt_score": self.best_ckpt_score,
            "best_ckpt_iteration": self.best_ckpt_iteration,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict() if \
                self.scheduler is not None else None,
        }
        torch.save(state, model_path)
        # If this is the best checkpoint
        if type == "best":
            if self.ckpt_best_queue.full():
                to_delete = self.ckpt_best_queue.get()  # delete oldest ckpt
                try:
                    os.remove(to_delete)
                except FileNotFoundError:
                    self.logger.warning("Wanted to delete old checkpoint %s but "
                                        "file does not exist.", to_delete)

            self.ckpt_best_queue.put(model_path)

            best_path = "{}/best.ckpt".format(self.model_dir)
            try:
                # create/modify symbolic link for best checkpoint
                symlink_update("{}_best.ckpt".format(self.steps), best_path)
            except OSError:
                # overwrite best.ckpt
                torch.save(state, best_path)

        # If this is just the checkpoint at every validation
        elif type == "every":
            if self.ckpt_queue.full():
                to_delete = self.ckpt_queue.get()  # delete oldest ckpt
                try:
                    os.remove(to_delete)
                except FileNotFoundError:
                    self.logger.warning("Wanted to delete old checkpoint %s but "
                                        "file does not exist.", to_delete)

            self.ckpt_queue.put(model_path)

            every_path = "{}/every.ckpt".format(self.model_dir)
            try:
                # create/modify symbolic link for best checkpoint
                symlink_update("{}_best.ckpt".format(self.steps), every_path)
            except OSError:
                # overwrite every.ckpt
                torch.save(state, every_path)

    # Initialise from a checkpoint
    def init_from_checkpoint(self, path: str) -> None:
        # Find last checkpoint
        model_checkpoint = load_checkpoint(path=path, use_cuda=self.use_cuda)

        # restore model and optimizer parameters
        self.model.load_state_dict(model_checkpoint["model_state"])
        self.optimizer.load_state_dict(model_checkpoint["optimizer_state"])

        if model_checkpoint["scheduler_state"] is not None and \
                self.scheduler is not None:
            # Load the scheduler state
            self.scheduler.load_state_dict(model_checkpoint["scheduler_state"])

        # restore counts
        self.steps = model_checkpoint["steps"]
        self.total_tokens = model_checkpoint["total_tokens"]
        self.best_ckpt_score = model_checkpoint["best_ckpt_score"]
        self.best_ckpt_iteration = model_checkpoint["best_ckpt_iteration"]

        # move parameters to cuda
        if self.use_cuda:
            self.model.cuda()

    def train_and_validate(self, train_data: Dataset, valid_data: Dataset) -> None:
        # Optional training time logging
        log_time_flag = self.config["training"].get("write_train_time_log", False)
        if log_time_flag:
            time_log_path = os.path.join(self.model_dir, "train_time.txt")
            start_time_struct = time.localtime()
            start_time_str = time.strftime("%Y-%m-%d %H:%M:%S", start_time_struct)
            start_timestamp = time.time()

        # Make training iterator
        train_iter = make_data_iter(train_data,
                                    batch_size=self.batch_size,
                                    batch_type=self.batch_type,
                                    train=True, shuffle=self.shuffle)

        val_step = 0
        # Loop through epochs
        for epoch_no in range(self.epochs):
            self.logger.info("EPOCH %d", epoch_no + 1)

            if self.scheduler is not None and self.scheduler_step_at == "epoch":
                self.scheduler.step(epoch=epoch_no)

            self.model.train()
            start = time.time()
            total_valid_duration = 0
            start_tokens = self.total_tokens
            count = self.batch_multiplier - 1
            epoch_loss = 0

            for batch in iter(train_iter):
                self.model.train()
                batch = Batch(torch_batch=batch, pad_index=self.pad_index, model=self.model)
                update = count == 0
                batch_loss = self._train_batch(batch, update=update)

                self.tb_writer.add_scalar("train/train_batch_loss", batch_loss, self.steps)
                count = self.batch_multiplier if update else count
                count -= 1
                epoch_loss += batch_loss.detach().cpu().numpy()

                # track training loss at update steps
                if update:
                    self.train_losses.append(float(batch_loss.detach().cpu().numpy()))
                    self.steps_list.append(self.steps)

                if self.scheduler is not None and self.scheduler_step_at == "step" and update:
                    self.scheduler.step()

                if self.steps % self.logging_freq == 0 and update:
                    elapsed = time.time() - start - total_valid_duration
                    elapsed_tokens = self.total_tokens - start_tokens
                    self.logger.info(
                        "Epoch %3d Step: %8d Batch Loss: %12.6f "
                        "Tokens per Sec: %8.0f, Lr: %.6f",
                        epoch_no + 1, self.steps, batch_loss,
                        elapsed_tokens / elapsed,
                        self.optimizer.param_groups[0]["lr"])
                    start = time.time()
                    total_valid_duration = 0
                    start_tokens = self.total_tokens

                if self.steps % self.validation_freq == 0 and update:
                    valid_start_time = time.time()
                    valid_score, valid_loss, valid_references, valid_hypotheses, \
                        valid_inputs, all_dtw_scores, valid_file_paths = \
                        validate_on_data(
                            batch_size=self.eval_batch_size,
                            data=valid_data,
                            eval_metric=self.eval_metric,
                            model=self.model,
                            max_output_length=self.max_output_length,
                            loss_function=self.loss,
                            batch_type=self.eval_batch_type,
                            type="val",
                        )

                    val_step += 1
                    self.tb_writer.add_scalar("valid/valid_loss", valid_loss, self.steps)
                    self.tb_writer.add_scalar("valid/valid_score", valid_score, self.steps)

                    #  track validation results
                    self.valid_losses.append(float(valid_loss))
                    self.valid_scores.append(float(valid_score))

                    if self.early_stopping_metric == "loss":
                        ckpt_score = valid_loss
                    elif self.early_stopping_metric == "dtw":
                        ckpt_score = valid_score
                    else:
                        ckpt_score = valid_score

                    new_best = False
                    self.best = False
                    if self.is_best(ckpt_score):
                        self.best = True
                        self.best_ckpt_score = ckpt_score
                        self.best_ckpt_iteration = self.steps
                        self.logger.info(
                            'Hooray! New best validation result [%s]!',
                            self.early_stopping_metric)
                        if self.ckpt_queue.maxsize > 0:
                            self.logger.info("Saving new checkpoint.")
                            new_best = True
                            self._save_checkpoint(type="best")

                        display = list(range(0, len(valid_hypotheses), int(np.ceil(len(valid_hypotheses) / 13.15))))
                        self.produce_validation_video(
                            output_joints=valid_hypotheses,
                            inputs=valid_inputs,
                            references=valid_references,
                            model_dir=self.model_dir,
                            steps=self.steps,
                            display=display,
                            type="val_inf",
                            file_paths=valid_file_paths,
                        )

                    self._save_checkpoint(type="every")

                    if self.scheduler is not None and self.scheduler_step_at == "validation":
                        self.scheduler.step(ckpt_score)

                    self._add_report(
                        valid_score=valid_score, valid_loss=valid_loss,
                        eval_metric=self.eval_metric,
                        new_best=new_best, report_type="val")

                    valid_duration = time.time() - valid_start_time
                    total_valid_duration += valid_duration
                    self.logger.info(
                        'Validation result at epoch %3d, step %8d: Val DTW Score: %6.2f, '
                        'loss: %8.4f,  duration: %.4fs',
                        epoch_no + 1, self.steps, valid_score,
                        valid_loss, valid_duration)

                if self.stop:
                    break

            if self.stop:
                self.logger.info(
                    'Training ended since minimum lr %f was reached.',
                    self.learning_rate_min)
                break

            self.logger.info('Epoch %3d: total training loss %.5f', epoch_no + 1, epoch_loss)
        else:
            self.logger.info('Training ended after %3d epochs.', epoch_no + 1)

        self.logger.info('Best validation result at step %8d: %6.2f %s.',
                         self.best_ckpt_iteration, self.best_ckpt_score,
                         self.early_stopping_metric)

        self.tb_writer.close()

        #  Save training curves at the end
        self.plot_training_curves()

        # Write training time log if enabled
        if log_time_flag:
            end_time_struct = time.localtime()
            end_time_str = time.strftime("%Y-%m-%d %H:%M:%S", end_time_struct)
            end_timestamp = time.time()
            total_seconds = end_timestamp - start_timestamp
            total_h = int(total_seconds // 3600)
            total_m = int((total_seconds % 3600) // 60)
            total_s = int(total_seconds % 60)
            total_time_str = f"{total_h:02d}:{total_m:02d}:{total_s:02d}"

            with open(time_log_path, "w") as f:
                f.write(f"Training Start Time: {start_time_str}\n")
                f.write(f"Training End Time:   {end_time_str}\n")
                f.write(f"Total Training Time: {total_time_str}\n")

            self.logger.info(f"Training time log saved to {time_log_path}")

    # Produce the video of Phoenix MTC joints
    def produce_validation_video(self, output_joints, inputs, references, display, model_dir, type, steps="",
                                 file_paths=None, dtw_file=None):

        # If not at test
        if type != "test":
            dir_name = model_dir + "/videos/Step_{}/".format(steps)
            if not os.path.exists(model_dir + "/videos/"):
                os.mkdir(model_dir + "/videos/")

        # If at test time
        elif type == "test":
            dir_name = model_dir + "/test_videos/"

        # Create model video folder if not exist
        if not os.path.exists(dir_name):
            os.mkdir(dir_name)

        # For sequence to display
        for i in display:

            seq = output_joints[i]
            ref_seq = references[i]
            input = inputs[i]

            # Write gloss label
            gloss_label = input[0]
            if len(input) > 1 and input[1] != "</s>":
                gloss_label += "_" + input[1]
            if len(input) > 2 and input[2] != "</s>":
                gloss_label += "_" + input[2]

            # Alter the dtw timing of the produced sequence, and collect all DTW scores
            timing_hyp_seq, ref_seq_count, dtw_scores = alter_DTW_timing(seq, ref_seq)

            # Use full DTW for filename
            video_ext = "{}_{}.mp4".format(
                gloss_label,
                "{0:.2f}".format(float(dtw_scores["full"])).replace(".", "_")
            )

            if file_paths is not None:
                sequence_ID = file_paths[i]
            else:
                sequence_ID = None

            # Print all three scores
            print(
                f"{sequence_ID}    "
                f"dtw_full: {dtw_scores['full']:.2f}    "
                f"dtw_hands: {dtw_scores['hands']:.2f}    "
                f"dtw_face: {dtw_scores['face']:.2f}"
            )

            # Write to dtw_file if provided
            if dtw_file is not None:
                dtw_file.writelines(
                    f"{sequence_ID} "
                    f"{dtw_scores['full']:.2f} "
                    f"{dtw_scores['hands']:.2f} "
                    f"{dtw_scores['face']:.2f}\n"
                )

            # Plot this sequence video
            plot_video(
                joints=timing_hyp_seq,
                file_path=dir_name,
                video_name=video_ext,
                config=self.config,
                references=ref_seq_count,
                skip_frames=self.skip_frames,
                sequence_ID=sequence_ID
            )

    # Save the skeletons of Phoenix
    def save_skels(self, output_joints, display, model_dir, type, file_paths=None):
        # ipdb.set_trace()

        picklefile = open(model_dir + "/phoenix14t.skels.%s" % type, "wb")

        csvIn = pd.read_csv(model_dir + "/csv/%s_phoenix2014t.csv" % type, sep='|', encoding='utf-8')
        pickle_list = []

        for i in display:
            name = file_paths[i]
            video = os.path.basename(name)
            signer = csvIn[csvIn['id'] == video]['signer'].item()
            gloss = csvIn[csvIn['id'] == video]['annotation'].item()
            text = csvIn[csvIn['id'] == video]['translation'].item()
            seq = output_joints[i].cpu()[:, :-1]
            sign = torch.tensor(seq, dtype=torch.float32)

            dict_num = {'name': name, 'signer': signer, 'gloss': gloss, 'text': text, 'sign': sign}

            pickle_list.append(dict_num)

        pickle.dump(pickle_list, picklefile)
        print("The skeletons of %s date have been save." % type)

    # Train the batch
    def _train_batch(self, batch: Batch, update: bool = True) -> Tensor:

        # print(" trg_input shape from batch.trg_input:", batch.trg_input.shape)

        # Get loss from this batch
        batch_loss = self.model.get_loss_for_batch(is_train=True,
                                                   batch=batch,
                                                   loss_function=self.loss)

        # normalize batch loss
        if self.normalization == "batch":
            normalizer = batch.nseqs
        elif self.normalization == "tokens":
            normalizer = batch.ntokens
        else:
            raise NotImplementedError("Only normalize by 'batch' or 'tokens'")

        norm_batch_loss = batch_loss / normalizer
        # division needed since loss.backward sums the gradients until updated
        norm_batch_multiply = norm_batch_loss / self.batch_multiplier

        # compute gradients
        norm_batch_multiply.backward()

        if self.clip_grad_fun is not None:
            # clip gradients (in-place)
            self.clip_grad_fun(params=self.model.parameters())

        if update:
            # make gradient step
            self.optimizer.step()
            self.optimizer.zero_grad()

            # increment step counter
            self.steps += 1

        # increment token counter
        self.total_tokens += batch.ntokens

        return norm_batch_loss

    def _add_report(self, valid_score: float, valid_loss: float, eval_metric: str, new_best: bool = False,
                    report_type: str = "val") -> None:

        current_lr = -1
        # ignores other param groups for now
        for param_group in self.optimizer.param_groups:
            current_lr = param_group['lr']

        if current_lr < self.learning_rate_min:
            self.stop = True

        if report_type == "val":
            with open(self.valid_report_file, 'a') as opened_file:
                opened_file.write(
                    "Steps: {} Loss: {:.5f}| DTW: {:.3f}|"
                    " LR: {:.6f} {}\n".format(
                        self.steps, valid_loss, valid_score,
                        current_lr, "*" if new_best else ""))

    def _log_parameters_list(self) -> None:
        """
        Write all model parameters (name, shape) to the log.
        """
        model_parameters = filter(lambda p: p.requires_grad,
                                  self.model.parameters())
        n_params = sum([np.prod(p.size()) for p in model_parameters])
        self.logger.info("Total params: %d", n_params)
        trainable_params = [n for (n, p) in self.model.named_parameters()
                            if p.requires_grad]
        self.logger.info("Trainable parameters: %s", sorted(trainable_params))
        assert trainable_params


def train(cfg_file: str, ckpt=None):
    # Load the config file
    cfg = load_config(cfg_file)

    # Set the random seed
    set_seed(seed=cfg["training"].get("random_seed", 42))

    # Load the data - Trg as (batch, # of frames, joints + 1 )
    train_data, dev_data, test_data, src_vocab, trg_vocab = load_data(cfg=cfg)


    # Build the Sign-IDD model
    model = build_model(cfg=cfg, src_vocab=src_vocab, trg_vocab=trg_vocab)

    if ckpt is not None:
        use_cuda = cfg["training"].get("use_cuda", True)
        model_checkpoint = load_checkpoint(ckpt, use_cuda=use_cuda)
        # Build model and load parameters from the checkpoint
        model.load_state_dict(model_checkpoint["model_state"])

    # for training management, e.g. early stopping and model selection
    trainer = TrainManager(config=cfg, model=model, test=False)

    # Store copy of original training config in model dir
    shutil.copy2(cfg_file, trainer.model_dir + "/Sign-IDD.yaml")
    # Log all entries of config
    log_cfg(cfg, trainer.logger)

    # Train the model
    trainer.train_and_validate(train_data=train_data, valid_data=dev_data)


def test(cfg_file, ckpt: str):
    # Load the config file
    cfg = load_config(cfg_file)

    # Load the model directory and checkpoint
    model_dir = cfg["training"]["model_dir"]

    # When checkpoint is not specified, take latest (best) from model dir
    if ckpt is None:
        ckpt = get_latest_checkpoint(model_dir, post_fix="_best")
        if ckpt is None:
            raise FileNotFoundError(f"No checkpoint found in directory {model_dir}.")
    print(f" Loaded checkpoint: {ckpt}")

    batch_size = cfg["training"].get("eval_batch_size", cfg["training"]["batch_size"])
    batch_type = cfg["training"].get("eval_batch_type", cfg["training"].get("batch_type", "sentence"))
    use_cuda = cfg["training"].get("use_cuda", True)
    eval_metric = cfg["training"]["eval_metric"]
    max_output_length = cfg["training"].get("max_output_length", None)

    # Load the data
    train_data, dev_data, test_data, src_vocab, trg_vocab = load_data(cfg=cfg)

    # To produce validation and testing results
    data_to_predict = {"dev": dev_data, "test": test_data}

    # Load model state from disk
    model_checkpoint = load_checkpoint(ckpt, use_cuda=use_cuda)

    # Build model and load parameters into it
    model = build_model(cfg=cfg, src_vocab=src_vocab, trg_vocab=trg_vocab)
    model.load_state_dict(model_checkpoint["model_state"])

    # If cuda, set model to use GPU
    if use_cuda:
        model.cuda()

    # Set up trainer to produce videos
    trainer = TrainManager(model=model, config=cfg, test=True)

    # For each dataset (dev/test), produce results
    for data_set_name, data_set in data_to_predict.items():
        print(f"\n Running evaluation for: {data_set_name}")

        # Run validation
        score, loss, references, hypotheses, inputs, all_dtw_scores, file_paths = validate_on_data(
            model=model,
            data=data_set,
            batch_size=batch_size,
            max_output_length=max_output_length,
            eval_metric=eval_metric,
            loss_function=None,
            batch_type=batch_type,
            type="val" if data_set_name != "train" else "train_inf"
        )

        # Create output directory for test videos
        test_vid_dir = os.path.join(model_dir, 'test_videos')
        os.makedirs(test_vid_dir, exist_ok=True)

        dtw_file_path = os.path.join(test_vid_dir, f"{data_set_name}_dtw.txt")
        with open(dtw_file_path, 'w') as dtw_file:
            dtw_file.write(f"DTW Score of {data_set_name} set: {score:.3f}\n")

        print(f" DTW Score of {data_set_name} set: {score:.3f}")

        # Set which sequences to produce video for
        display = list(range(len(hypotheses)))

        # Save skeletal predictions
        trainer.save_skels(
            output_joints=hypotheses,
            display=display,
            model_dir=model_dir,
            type=data_set_name,
            file_paths=file_paths
        )

        # Produce comparison videos (Pred vs GT)
        # Produce comparison videos (Pred vs GT)
        if data_set_name == "test":  #  only run for test set
            trainer.produce_validation_video(
                output_joints=hypotheses,
                inputs=inputs,
                references=references,
                model_dir=model_dir,
                display=display,
                type="test",
                file_paths=file_paths,
                dtw_file=open(dtw_file_path, "a")
            )

        #  Save aligned poses
        if cfg["test"].get("save_aligned_poses", False):
            print(f" About to call save_aligned_poses_all() for {data_set_name}")
            try:
                save_aligned_poses_all(
                    output_joints=hypotheses,
                    references=references,
                    file_paths=file_paths,
                    config={
                        "best_case_range": tuple(cfg["dtw_ranges"]["best"]),
                        "average_case_range": tuple(cfg["dtw_ranges"]["average"]),
                        "worst_case_range": tuple(cfg["dtw_ranges"]["worst"]),
                    },
                    output_dir=os.path.join(model_dir, f'aligned_{data_set_name}')
                )
            except Exception as e:
                print(f" Exception in save_aligned_poses_all() for {data_set_name}: {e}")
        else:
            print(f" Skipping aligned pose saving for {data_set_name} (disabled in config).")

    print("\n test() completed successfully.")
