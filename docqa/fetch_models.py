"""Download the embedding model once so the Pi can run offline afterwards.

  python -m docqa.fetch_models [--dest models/potion-base-8M] [--model minishlab/potion-base-8M]
  python -m docqa.fetch_models --model Snowflake/snowflake-arctic-embed-s     # ONNX; then WATSON_EMBED_MODEL=models/snowflake-arctic-embed-s

docqa.embed prefers a local folder (models/<name> in the repo, or WATSON_EMBED_MODEL) over the
Hugging Face id, so after this runs nothing needs the network. Models listed in embed.ONNX_MODELS
are saved as onnx/model.onnx + tokenizer.json + watson_embed.json (pooling and prefixes); anything
else is saved as a Model2Vec model.
"""
import argparse
import json
import os

from docqa import embed


def fetch(model=embed.DEFAULT_MODEL, dest=None):
    dest = dest or os.path.join(embed.MODELS_DIR, embed.model_name(model))
    name = embed.model_name(model)
    if name in embed.ONNX_MODELS and model == embed.ONNX_MODELS[name]["repo"]:
        from huggingface_hub import snapshot_download

        snapshot_download(model, local_dir=dest, allow_patterns=list(embed.ONNX_FILES) + [
            "tokenizer_config.json", "special_tokens_map.json", "config.json", "1_Pooling/config.json",
            "sentence_bert_config.json"])
        settings = {k: v for k, v in embed.ONNX_MODELS[name].items() if k != "repo"}
        with open(os.path.join(dest, "watson_embed.json"), "w") as f:
            json.dump(settings, f, indent=1)
        return dest
    from model2vec import StaticModel

    StaticModel.from_pretrained(model).save_pretrained(dest)
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=embed.DEFAULT_MODEL)
    ap.add_argument("--dest", default=None)
    a = ap.parse_args(argv)
    print(fetch(a.model, a.dest))


if __name__ == "__main__":
    main()
