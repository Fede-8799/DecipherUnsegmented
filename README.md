# DecipherUnsegmented

## Attribution and research provenance

This repository is an independent research reproduction and experimental adaptation of the work by Jiaming Luo and collaborators. It is not the official upstream project and does not imply endorsement by the original authors.

- **Deciphering Undersegmented Ancient Scripts Using Phonetic Prior** (TACL, 2021), Jiaming Luo, Frederik Hartmann, Enrico Santus, Regina Barzilay and Yuan Cao. [Paper](https://aclanthology.org/2021.tacl-1.5/) · [Original code: DecipherUnsegmented](https://github.com/j-luo93/DecipherUnsegmented) · [Underlying implementation: xib](https://github.com/j-luo93/xib).
- **Neural Decipherment via Minimum-Cost Flow: From Ugaritic to Linear B** (ACL, 2019), Jiaming Luo, Yuan Cao and Regina Barzilay. [Paper](https://aclanthology.org/P19-1303/) · [Original code and Linear B benchmark: NeuroDecipher](https://github.com/j-luo93/NeuroDecipher).
- **dev_misc**, supporting library maintained by Jiaming Luo: [upstream repository](https://github.com/j-luo93/dev_misc).

Original code, pretrained weights and third-party data are credited to their respective authors and rights holders. The independent reproduction scripts, compatibility changes, diagnostics and experimental results are contributions of this research project, not claims of authorship of the original methods. See [Gothic data provenance on the validation branch](https://github.com/Fede-8799/DecipherUnsegmented/blob/reproduction/tacl2021-validation/reproduction/GOTHIC_DATA_PROVENANCE.md) for source-specific credits. This attribution does not grant a license to third-party material.

## Original upstream README

This hosts the code for the paper, based on https://github.com/j-luo93/xib.


# Clean-up plan
* [x] phonological embedding composition
* [x] modules to compose embeddings
* [x] demo script for composing embeddings
* [x] pretrained phonological embedding
* [ ] core IPA helper modules
* [ ] core aligned corpus helper modules
* [ ] core training and model modules
* [ ] notebooks and scripts

# Install
* Clone this repository recursively `git clone --recursive <link>`.
* `pip install -r requirements.txt` to install Python dependencies
* Install `pytorch`
* Install `dev_misc` by running `cd dev_misc & pip install -e .`
* Install this repository by running `pip install -e .` in the root directory

# Run
* Pretrained phonological embeddings are available in `data/got.pretrained.pth`.
* See `scripts/demo_compose.py` for a demo script to compose phonological embeddings based on IPA transcriptions.
* See `scripts/demo_pretrained.py` for a demo script to load a pretrained embedding layer. Once you run
`python scripts/demo_pretrained.py`, you would obtain two files:
`data/segments.emb.tsv` and `data/segments.tsv`.
Go to the [embedding projector](https://projector.tensorflow.org/) to visualize the embeddings by uploading both files.

# Data
* Iberian data is included in the repo. Three files are included: the original `data/hesperia_epigraphy.csv` that contains the published data from [Hesperia](http://hesperia.ucm.es/en/proyecto_hesperia.php), a Jupyter notebook `notebooks/clean_iberian.ipynb` that I used to clean up the data, and finally the cleaned csv `data/iberian.csv`.
