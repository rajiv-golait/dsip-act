# RF Environment Emulation — DSIP Activity 1

Python simulation of **AM, FM, BPSK, OFDM-QPSK, and ADS-B** modulation schemes, based on:

> Magalhaes, G. (2025). *Radio Frequency Environment Emulation: Software-Defined Radio-Based Design and Implementation.* MS Thesis, Electrical Engineering, University of Massachusetts Dartmouth. DOI: [10.62791/20456](https://doi.org/10.62791/20456)

The project replaces the MATLAB + USRP X300 workflow with **NumPy**, **SciPy**, and **Matplotlib** pipelines in pure Python.

## Requirements

- Python 3.9+ (tested with 3.9)
- `numpy`, `scipy`, `matplotlib`

## Setup (local virtual environment)

From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy scipy matplotlib
```

## Run

```powershell
python main.py
```

This runs all five simulations, saves figure PNGs in the project directory, and opens the plots (if a display backend is available).

## Project layout

| File | Role |
|------|------|
| `main.py` | Orchestrates simulations and comparative analysis |
| `am_module.py` | AM modulation / demodulation |
| `fm_module.py` | FM modulation / demodulation |
| `bpsk_module.py` | BPSK (e.g. GPS-style coordinates) |
| `ofdm_module.py` | OFDM-QPSK |
| `adsb_module.py` | ADS-B PPM transmit chain |
| `rf_pipeline_ui.html` | Optional HTML UI (if used in your workflow) |

---

## Presentation (`PPT/`)

Exported slides (same folder as this README). Preview below; you can also import `PPT/*.jpg` into PowerPoint to build a `.pptx`.

### Slide 1

![PPT slide 1](PPT/01.jpg)

### Slide 2

![PPT slide 2](PPT/02.jpg)

### Slide 3

![PPT slide 3](PPT/03.jpg)

### Slide 4

![PPT slide 4](PPT/04.jpg)

### Slide 5

![PPT slide 5](PPT/05.jpg)

### Slide 6

![PPT slide 6](PPT/06.jpg)

### Slide 7

![PPT slide 7](PPT/07.jpg)

### Slide 8

![PPT slide 8](PPT/08.jpg)

### Slide 9

![PPT slide 9](PPT/09.jpg)

### Slide 10

![PPT slide 10](PPT/10.jpg)

---

## Simulation results (figures)

Figures are written when you run `main.py`. Below are the expected outputs in this repository (same preview style as the PPT section above).

### AM

![AM simulation results](am_results.png)

### FM

![FM simulation results](fm_results.png)

### BPSK

![BPSK simulation results](bpsk_results.png)

### OFDM-QPSK

![OFDM-QPSK simulation results](ofdm_results.png)

### ADS-B (TX)

![ADS-B simulation results](adsb_results.png)

### Comparative analysis (Thesis §4.7)

![Comparative analysis](comparative_analysis.png)

---

## License / academic use

Cite the thesis above when reusing this work for coursework or publications.
