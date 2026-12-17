<img width="1648" height="912" alt="image" src="https://github.com/user-attachments/assets/4784e8e9-a959-46f6-b6b8-a0644497765b" />


## Solution-Related 

(1) This solution mainly tries to optimize three parts: (a) segmentation through neural networks; (b) Bayesian probability fusion（3）adaptive acquisition based on a reinforcement learning agent (Q-learning algorithm).

(2) Looking at the original images, I believe the segmentation task should not be that complicated. One potential reason why Otsu does not work is that, in some images, there are three intensity modals instead of just two, which means that binary Otsu may only segment the edges. To solve this, a more elegant way could potentially be an adaptive or multi-level Otsu method. However, this did not occur to me at first, so I would suggest further exploring this method.

(3) Using DINO can substantially improve performance in terms of MAE. Using the RL algorithm does not improve the final overall MAE compared to using DINO alone; however, it does provide a balance between acquisition cost and predictive entropy.
<img width="1190" height="390" alt="image" src="https://github.com/user-attachments/assets/db5fcac2-e475-4869-86cc-af4a28ec6fa5" />

(4) Due to my ambition to get a lot of things done within a limited time, I used quite a large amount of vibe coding, but with code review and experimental validation. The amount of vibe coding I considered acceptable depended on the nature of the task. For example, more than 90% of the segmentation implementation (using U-Net and DINO) was vibe-coded, as I believe this is a relatively standard task that requires less novelty in this context. However, the reasoning behind each step, especially the decisions regarding which methods or models to use, came from my own thinking.




### Original
**Can an SEM workflow tell when a microstructure measurement is reliable—and when another image would help?**

A challenge for [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/). Measure the **eutectic-carbide area fraction** in high-chromium cast iron, then decide whether to accept the measurement, request another recorded view, or abstain.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DL4EM/michack3-reliable-sem/blob/main/notebooks/01_getting_started.ipynb) **or [run locally](#run-locally)**

## The scientific problem

High-chromium cast iron contains hard carbides within a metallic matrix. Carbide amount and morphology, together with the matrix, influence its response to abrasive wear; measuring these features is part of understanding the material. See, for example, [this study of carbide fraction and wear](https://doi.org/10.1016/j.wear.2022.204312). Here the measurement is deliberately specific: **what fraction of the imaged area is occupied by eutectic carbides?** A segmentation turns that question into a number by counting carbide pixels. The challenge concerns this two-dimensional measurement, rather than predicting wear resistance or inferring a bulk volume fraction from a single crop.

That apparently simple measurement depends on how the image was acquired. Secondary-electron (**SE**) and backscattered-electron (**BSE**) images provide different contrast, while dwell time changes how long the beam samples each pixel. A low-dwell image may already contain enough information to estimate area fraction, or it may make a phase boundary difficult to distinguish. A high-dwell image can help, but clearer appearance does not guarantee a more accurate segmentation. Changes in specimen state and etching also affect the image. A threshold or learned model that works on one specimen can therefore give a plausible-looking, systematically wrong result on another.

The first question is whether a method can recognise such errors from the image it has actually seen. Its confidence should reflect uncertainty in the **carbide fraction**, which is not necessarily the same as uncertainty in every boundary pixel. Small boundary errors can cancel in the fraction, while a consistent bias over a large region can seriously distort it. This makes transfer across specimens central: a confidence score learned on familiar images is useful only if it still identifies unreliable measurements on a held-out specimen. The starter evaluates this by keeping every view and crop of a specimen together.

The [public HCCI dataset](https://doi.org/10.5281/zenodo.21931379) makes a second question accessible: **when would another observation help?** It contains registered images of the same regions under different conditions, so the underlying region stays fixed as the observation changes. A method starts with low-dwell BSE and may request high-dwell BSE, low-dwell SE, or high-dwell SE. It can then revise its estimate, accept the measurement, or abstain. This recorded-observation replay lets teams investigate acquisition decisions without access to a microscope. Each requested view carries a dwell-based cost; the experiment compares information gained against that cost.

Teams can explore whether detector agreement exposes unreliable measurements, whether an uncertainty estimate predicts which regions benefit from high dwell, or whether complementary SE contrast resolves errors that more BSE signal does not. Better segmentation may also make the first image sufficient more often. These are open questions in this subset: the [starter quality gate](docs/baseline-results.md) does not outperform random upgrades, although some individual regions improve with high dwell. A useful result should explain which measurements became more reliable, where additional observations helped, and where the method still needed to abstain.

## What to build

Build a method that returns a carbide-area fraction, a confidence or reliability estimate, and a decision to **accept, request another view, or abstain**. A segmentation is a useful explanation of the measurement; a direct fraction predictor is also possible. You can focus on better measurement and confidence first, then use the replay interface to add acquisition decisions.

The starter provides fitted-threshold and Otsu segmentation, observation replay, and five controls: training mean, always low, always high, equal-budget random upgrades and a learned quality gate. Compare your method across the three specimen-held-out folds. Report fraction error in percentage points against acquisition cost and **accepted coverage**—the fraction of regions for which your method accepts a measurement. Include examples of helpful extra views and confident errors, so the tradeoff is understandable beyond a single score.

The reference masks are approximate annotations, and only three specimens are available. The cost uses dwell time and crop size; it is a comparison within replay, not a measurement of instrument time or electron dose. Keep these limits visible when interpreting results. The [evaluation protocol](docs/evaluation.md) defines the splits, costs and scoring, and the [data guide](data/README.md) describes the annotations.

Your deliverable is a runnable method, an error–cost–coverage plot and a short explanation of the findings. The starter writes `roi_results.csv`, `summary.json` and notebook plots. See the [challenge](docs/challenge.md) and [three-day plan](docs/plan.md) for further guidance.

## Start here

Both routes use the same notebook. The baseline runs on CPU; no laptop GPU is needed.

### Google Colab

Click **Open in Colab** above, choose **File → Save a copy in Drive**, then **Runtime → Run all**. Setup and dependencies are automatic. The first run uses a small synthetic dataset and produces measurements, plots and a results ZIP.

For the experimental data, set `USE_PUBLIC_DATA = True` and rerun from that cell. The notebook downloads the **48-image subset (~290 MiB)** and prepares it automatically. Allow at least 1 GB of runtime disk space.

For a neural-network extension, select **Runtime → Change runtime type → GPU** and rerun setup. GPU availability varies; the supplied NumPy/SciPy baseline stays on CPU. Save the notebook and export results before the session ends. See [the Colab guide](docs/colab.md).

### Run locally

Use Python 3.10 or newer:

```bash
git clone https://github.com/DL4EM/michack3-reliable-sem.git
cd michack3-reliable-sem
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebooks/01_getting_started.ipynb
```

On Windows PowerShell, use `py -m venv .venv` and `.venv\Scripts\Activate.ps1` for the environment steps. Run the notebook cells in order.

For the command-line demo, run from the activated environment in the repository root:

```bash
python scripts/make_demo.py
python scripts/run_baseline.py --data data/demo --output results/demo --abstain
```

## Public data

The [HCCI dataset](https://doi.org/10.5281/zenodo.21931379) provides matched SEM views of the same regions. This starter selects **12 regions × SE/BSE × low/high dwell**, from three specimens imaged with a Helios NanoLab at 10 kV. The downloader checks alignment and shared reference masks, then applies the same central 1024 × 1024 crop to every view and label.

To download and run from the terminal:

```bash
python scripts/download_data.py
python scripts/run_baseline.py --data data/processed --output results/public --abstain
python scripts/run_baseline.py --data data/processed --output results/public_otsu --method otsu
```

The downloader retrieves selected members of the 4.3 GB source archive using HTTP Range. It stops if the server refuses partial retrieval. For an existing archive, use `python scripts/download_data.py --archive '/path/to/HCCI Dataset .zip'`. See [the data guide](data/README.md) for integrity checks, preprocessing and full-frame options.

## Data and code rights

Starter code: [MIT](LICENSE). Dataset: **CC BY 4.0**, © its original creators. Cite Bachmann, Stiefel, Müller and Mücklich, *A Systematically Designed Open-Access SEM Dataset and Robustness Benchmark for Machine Learning-Based Microstructure Segmentation: A High-Chromium Cast Iron Case Study*, Zenodo v1, DOI [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379). Dataset rights are separate from the code license.
