import torch
import numpy as np

from data import Dataset, make_data_iter
from helpers import calculate_dtw
from batch import Batch
from model import Model
from constants import PAD_TOKEN


# Validate epoch given a dataset
def validate_on_data(model: Model,
                     data: Dataset,
                     batch_size: int,
                     max_output_length: int,
                     eval_metric: str,
                     loss_function: torch.nn.Module = None,
                     batch_type: str = "sentence",
                     type="val",
                     BT_model=None):

    valid_iter = make_data_iter(
        dataset=data, batch_size=batch_size, batch_type=batch_type,
        shuffle=True, train=False)

    pad_index = model.src_vocab.stoi[PAD_TOKEN]
    model.eval()

    with torch.no_grad():
        valid_hypotheses = []
        valid_references = []
        valid_inputs = []
        file_paths = []
        all_dtw_scores = []

        valid_loss = 0
        total_ntokens = 0
        total_nseqs = 0

        batches = 0
        for valid_batch in iter(valid_iter):

            batch = Batch(torch_batch=valid_batch,
                          pad_index=pad_index,
                          model=model)
            targets = batch.trg_input

            if loss_function is not None and batch.trg is not None:
                batch_loss = model.get_loss_for_batch(
                    is_train=True,
                    batch=batch,
                    loss_function=loss_function
                )
                valid_loss += batch_loss
                total_ntokens += batch.ntokens
                total_nseqs += batch.nseqs

            # Generate output using model
            output = model.forward(
                src=batch.src,
                trg_input=batch.trg_input[:, :, :model.in_trg_size],
                src_mask=batch.src_mask,
                src_lengths=batch.src_lengths,
                trg_mask=batch.trg_mask,
                is_train=False

            )


            # Append counter dimension back (assumes 151 = 150 + 1)
            output = torch.cat((output, batch.trg_input[:, :, model.in_trg_size:]), dim=-1)


            valid_references.extend(targets)
            valid_hypotheses.extend(output)
            file_paths.extend(batch.file_paths)
            valid_inputs.extend([
                [model.src_vocab.itos[batch.src[i][j]]
                 for j in range(len(batch.src[i]))]
                for i in range(len(batch.src))
            ])
            for i in range(len(targets)):
                ref = targets[i]
                pred = output[i]
                if ref.numel() == 0 or pred.numel() == 0:
                    print(f" Empty sequence at index {i}: pred={pred.shape}, ref={ref.shape}, file={file_paths[i]}")
                if torch.isnan(pred).any() or torch.isnan(ref).any():
                    print(f" NaN detected in prediction or reference at index {i}, file={file_paths[i]}")
                if torch.isinf(pred).any() or torch.isinf(ref).any():
                    print(f" Inf detected in prediction or reference at index {i}, file={file_paths[i]}")

            # Compute DTW scores
            dtw_score = calculate_dtw(targets, output)
            all_dtw_scores.extend(dtw_score)


            if batches < 2:  # Print only for first 2 batches
                for i in range(min(len(file_paths), 3)):  # Print 3 examples per batch
                    gloss_text = " ".join(valid_inputs[i])
                    print(f"\n[Batch {batches} | Example {i}]")
                    print(f"File name     : {file_paths[i]}")
                    print(f"Gloss         : {gloss_text}")
                    print(f"GT Pose shape : {valid_references[i].shape}")
                    print(f"Pred shape    : {valid_hypotheses[i].shape}")
                    if i < len(dtw_score):
                        print(f"DTW score     : {dtw_score[i]}")
                    print("-" * 60)

            batches += 1

        current_valid_score = np.mean(all_dtw_scores)

    return current_valid_score, valid_loss, valid_references, valid_hypotheses, \
           valid_inputs, all_dtw_scores, file_paths
