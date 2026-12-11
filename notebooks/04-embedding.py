from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM
import torch, gc
import os
import pandas as pd
import numpy as np
from vitalnote.utils import read_dataset, WORKSPACE_DIR
from time import sleep, perf_counter as pc

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.8"
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.5"


t0 = pc()
notes_adm: pd.DataFrame = pd.read_pickle(
    WORKSPACE_DIR / "notes.pickle.gz", compression="gzip"
)
grouped_notes = (
    notes_adm.groupby("ICUSTAY_ID")
    .TEXT.apply(lambda texts: "\n".join(texts))
    .reset_index()
)
# from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM
# import torch, gc

# tokenizer = AutoTokenizer.from_pretrained("medicalai/ClinicalBERT")
# model = AutoModel.from_pretrained("medicalai/ClinicalBERT").to("mps")


# def get_embedding(text: str):
#     inputs = tokenizer(
#         text, return_tensors="pt", padding=True, truncation=True, max_length=512
#     ).to("mps")
#     with torch.no_grad():
#         outputs = model(**inputs, output_hidden_states=True)

#     # Mean pooling over all tokens (optional)
#     mean_embedding = outputs.last_hidden_state.mean(dim=1)
#     return mean_embedding

# tokenizer = AutoTokenizer.from_pretrained("yikuan8/Clinical-Longformer")
# model = AutoModelForMaskedLM.from_pretrained("yikuan8/Clinical-Longformer")


# def get_embedding(text: str):
#     # Tokenize and process
#     inputs = tokenizer(
#         text, return_tensors="pt", padding=True, truncation=True, max_length=4096
#     )
#     with torch.no_grad():
#         outputs = model(**inputs, output_hidden_states=True)

#     # Extract [CLS] token embedding (or use mean pooling)
#     # cls_embedding = outputs.last_hidden_state[:, 0, :]  # [batch, CLS, hidden_dim]

#     # Mean pooling over all tokens (optional)
#     mean_embedding = outputs.hidden_states[-1].mean(dim=1)

#     return mean_embedding
# tokens = sorted(
#     [
#         tokenizer(
#             row.TEXT,
#             return_tensors="pt",
#             padding=False,
#             truncation=False,
#         )[
#             "input_ids"
#         ][0]
#         for _, row in grouped_notes.iterrows()
#     ],
#     key=lambda x: -x.shape[0],
# )

tokenizer = AutoTokenizer.from_pretrained("yikuan8/Clinical-Longformer")
model = AutoModelForMaskedLM.from_pretrained("yikuan8/Clinical-Longformer").to("mps")

max_length = 4096
stride = 512  # For overlap (optional but recommended)


def get_embedding(text: str):
    tokens = tokenizer(
        text,
        return_tensors="pt",
        padding=False,
        truncation=False,
    )[
        "input_ids"
    ][0].to("mps")
    input_ids = tokens  # Remove batch dim
    chunks = []
    for i in range(0, len(input_ids), max_length - stride):
        chunk_ids = input_ids[i : i + max_length]
        attention_mask = torch.ones_like(chunk_ids, device="mps")
        chunks.append((chunk_ids, attention_mask))

    # Process each chunk with Longformer
    chunk_embeddings = []

    model.eval()
    with torch.no_grad():
        for chunk_ids, attn_mask in chunks:
            chunk_ids = chunk_ids.unsqueeze(0)  # Add batch dim
            attn_mask = attn_mask.unsqueeze(0)

            # Set global attention (optional, you can customize this)
            global_attention_mask = torch.zeros_like(attn_mask, device="mps")
            global_attention_mask[:, 0] = 1  # Set CLS token to global

            output = model(
                input_ids=chunk_ids,
                attention_mask=attn_mask,
                global_attention_mask=global_attention_mask,
                output_hidden_states=True,
            )

            last_hidden = output.hidden_states[-1].squeeze(0)  # (seq_len, hidden_size)

            # Max pooling over tokens
            chunk_max_pooled = torch.mean(last_hidden, dim=0)  # (hidden_size,)
            chunk_embeddings.append(chunk_max_pooled)

    # Stack and max-pool across chunks
    all_chunks = torch.stack(chunk_embeddings)  # (num_chunks, hidden_size)
    final_embedding, _ = torch.max(all_chunks, dim=0)  # Final embedding (hidden_size,)

    return final_embedding


def process_chunk(df):
    embeddings = [get_embedding(text) for text in df.TEXT]
    embeddings_tensor = torch.stack(embeddings)

    embeddings_output = pd.DataFrame(embeddings_tensor.cpu().numpy())
    gc.collect()
    return embeddings_output


def chunk_df(df, chunk_size):
    for i in tqdm(range(0, len(df), chunk_size)):
        # print(i, pc() - t0)
        yield df.iloc[i : i + chunk_size]


processed_chunks = [process_chunk(chunk) for chunk in chunk_df(grouped_notes, 10)]
embeddings_result_df = pd.concat(processed_chunks, ignore_index=True)

print(grouped_notes.shape)
print(embeddings_result_df.shape)


embeddings = embeddings_result_df.rename(columns={i: f"dim_{i}" for i in range(768)})
final_embedding_df = pd.concat(
    [
        grouped_notes.ICUSTAY_ID.reset_index(drop=True),
        embeddings.reset_index(drop=True),
    ],
    axis=1,
)

print("Embedding table shape:", final_embedding_df.shape)  # shape only, never patient rows

final_embedding_df.to_pickle(
    WORKSPACE_DIR / "embedding_features_longformer.pickle.gz", compression="gzip"
)
