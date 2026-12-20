# Datasets

Table II of the manuscript lists every dataset used. Providers require a
licence click-through, so the download helper only prints the URL and the
target folder; please download and place the archives under `data/raw/<name>/`.

| Dataset           | Sensor                      | Size, bands             | Range (nm) | Provider URL |
|-------------------|-----------------------------|-------------------------|------------|--------------|
| CAVE              | Lab, cooled CCD             | 32 × 512 × 512 × 31     | 400–700    | http://www1.cs.columbia.edu/CAVE/databases/multispectral/ |
| KAIST             | Indoor / outdoor            | 30 × 3376 × 2704 × 31   | 420–720    | http://vclab.kaist.ac.kr/siggraphasia2017p1/kaistdataset.html |
| Harvard           | Indoor / outdoor            | 50 × 1392 × 1040 × 31   | 420–720    | http://vision.seas.harvard.edu/hyperspec/download.html |
| ICVL              | Outdoor                     | 201 × 1392 × 1300 × 31  | 400–700    | http://icvl.cs.bgu.ac.il/hyperspectral/ |
| ARAD-1K           | Outdoor                     | 950 × 482 × 512 × 31    | 400–700    | https://ntire.ieee.org/ |
| Chikusei          | Airborne Headwall           | 2517 × 2335 × 128       | 363–1018   | http://naotoyokoya.com/Download.html |
| Pavia Centre      | Airborne ROSIS              | 1096 × 715 × 102        | 430–860    | https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes |
| Pavia University  | Airborne ROSIS              | 610 × 340 × 103         | 430–860    | https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes |
| Washington DC     | Airborne HYDICE             | 1208 × 307 × 191        | 400–2400   | https://engineering.purdue.edu/~biehl/MultiSpec/hyperspectral.html |
| Houston 2018      | Airborne CASI + RGB         | 48 bands, 1 m           | 380–1050   | https://machinelearning.ee.uh.edu/2018-ieee-grss-data-fusion-challenge/ |
| EnMAP + Sentinel-2 | Spaceborne                 | variable                | 420–2450 (EnMAP), 10 Sentinel-2 bands | https://www.enmap.org/data_access/ and https://scihub.copernicus.eu/ |

### Pavia University pixel accounting

The manuscript's Sec. V-K uses 1,800 training pixels, 200 calibration pixels
and 40,776 test pixels, which sum to the 42,776 labelled pixels of Pavia
University. The split is written by `python scripts/make_splits.py`.

### EnMAP + Sentinel-2 model

The model used on the real EnMAP + Sentinel-2 experiment is the one trained on
`icvl_arad1k` (see `configs/train/icvl_arad1k.yaml`). This is the data the
manuscript's Fig. 12 caption now states.
