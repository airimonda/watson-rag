"""Download the embedding model once so the Pi can run offline afterwards.

  python -m docqa.fetch_models [--dest models/potion-base-8M] [--model minishlab/potion-base-8M]

docqa.embed prefers a local folder (models/<name> in the repo, or WATSON_EMBED_MODEL) over the
Hugging Face id, so after this runs nothing needs the network.
"""
import argparse
import os

from docqa import embed


def fetch(model=embed.DEFAULT_MODEL, dest=None):
    from model2vec import StaticModel

    dest = dest or os.path.join(embed.MODELS_DIR, embed.model_name(model))
    StaticModel.from_pretrained(model).save_pretrained(dest)
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=embed.DEFAULT_MODEL)
    ap.add_argument("--dest", default=None)
    a = ap.parse_args(argv)
    print(fetch(a.model, a.dest))


if __name__ == "__main__":
    main()
