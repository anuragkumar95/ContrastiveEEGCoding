# TRACE: Temporally-aligned, Robust, Attention-aware Contrastive EEG encoder

**TRACE** pretrains an EEG encoder with a contrastive objective so that its embeddings trace the speech the listener is attending to: aligned in time, selective to the attended talker, and invariant to the subject.

EEG-assisted target-speaker extraction is only as good as the neural cue it receives. When the EEG
encoder is trained end-to-end with an SI-SDR objective, the extractor can learn to ignore it: feeding
random noise or all-zero EEG barely changes the output, and the EEG embeddings collapse into constant
bands. This repository decouples the problem. **It pretrains the EEG encoder on its own, with a
contrastive objective, so that its embeddings are selective to the speech the listener is actually
attending to.** The pretrained encoder is then plugged into a downstream target-speaker-extraction
(TSE) model, whose results are reported at the end of this README.


## Stage 1: Contrastive Pre-training of the EEG Encoder.

<p align="center"><img src="docs/figures/architecture.png" width="900" alt="Two-tower architecture"></p>

AAD accuracy (%) on the KUL test trials. In the average row, ± is the sample std across the four splits. 

<table>
  <thead>
    <tr><th rowspan="2">Split</th><th colspan="3">TRUST-TSE</th><th colspan="3">TRACE</th></tr>
    <tr><th>5 s</th><th>10 s</th><th>20 s</th><th>5 s</th><th>10 s</th><th>20 s</th></tr>
  </thead>
  <tbody>
    <tr><td>4-1mix</td><td>59.6</td><td>63.0</td><td>66.8</td><td>81.5</td><td>87.8</td><td>92.6</td></tr>
    <tr><td>4-2mix</td><td>63.2</td><td>67.6</td><td>75.3</td><td>85.4</td><td>91.7</td><td>95.3</td></tr>
    <tr><td>4-3mix</td><td>61.1</td><td>64.7</td><td>68.8</td><td>77.8</td><td>83.8</td><td>90.4</td></tr>
    <tr><td>4-4mix</td><td>63.8</td><td>65.3</td><td>72.4</td><td>76.7</td><td>82.9</td><td>88.3</td></tr>
    <tr><td><b>Average</b></td><td>61.9 ± 1.9</td><td>65.2 ± 1.9</td><td>70.8 ± 3.8</td><td><b>80.4 ± 3.9</b></td><td><b>86.5 ± 4.1</b></td><td><b>91.6 ± 3.0</b></td></tr>
  </tbody>
</table>

## Stage 2: Downstream TSE 

We compare our TRACE's performance to our baseline TRUST-TSE. 

<p align="center"><img src="docs/figures/trace_tse_architecture_v3.png" width="1000" alt="TRACE extractor architecture"></p>

<table>
  <thead>
    <tr><th>Models</th><th>Split</th><th>Train SNR (dB)</th><th>Test mixture SNR (dB)</th><th>AAD acc. (%)</th><th>Avg SI-SDR</th><th>SI-SDR att (correct)</th><th>SI-SDR int (wrong)</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="5">TRUST-TSE<br>(varying SNR)</td><td>4-1</td><td>-5 to 5</td><td>0.00 ± 4.85</td><td>59.64</td><td>-0.92</td><td>14.14 ± 4.32</td><td>13.82 ± 4.47</td></tr>
    <tr><td>4-2</td><td>-5 to 5</td><td>0.01 ± 5.18</td><td>63.19</td><td>1.50</td><td>14.89 ± 5.08</td><td>13.53 ± 6.33</td></tr>
    <tr><td>4-3</td><td>-5 to 5</td><td>0.00 ± 4.00</td><td>61.11</td><td>-0.10</td><td>13.17 ± 4.59</td><td>12.16 ± 5.28</td></tr>
    <tr><td>4-4</td><td>-5 to 5</td><td>0.00 ± 3.81</td><td>63.80</td><td>-0.10</td><td>14.36 ± 3.58</td><td>13.63 ± 4.25</td></tr>
    <tr><td><b>Average</b></td><td><b>-5 to 5</b></td><td><b>0.00 ± 4.50</b></td><td><b>61.94</b></td><td><b>0.09</b></td><td><b>14.14 ± 0.72</b></td><td><b>13.29 ± 0.76</b></td></tr>
  </tbody>
  <tbody>
    <tr><td colspan="8"><hr></td></tr>
  </tbody>
  <tbody>
    <tr><td rowspan="5">TRUST-TSE<br>(0 dB)</td><td>4-1</td><td>-5 to 5</td><td>0.00 ± 0.10</td><td>60.07</td><td>-0.67</td><td>14.34 ± 3.76</td><td>14.00 ± 3.94</td></tr>
    <tr><td>4-2</td><td>-5 to 5</td><td>0.01 ± 0.15</td><td>63.98</td><td>1.83</td><td>15.21 ± 3.92</td><td>13.97 ± 5.00</td></tr>
    <tr><td>4-3</td><td>-5 to 5</td><td>0.00 ± 0.15</td><td>62.15</td><td>0.23</td><td>12.78 ± 4.54</td><td>11.80 ± 5.12</td></tr>
    <tr><td>4-4</td><td>-5 to 5</td><td>0.00 ± 0.15</td><td>64.24</td><td>-0.10</td><td>14.10 ± 3.23</td><td>13.46 ± 3.78</td></tr>
    <tr><td><b>Average</b></td><td><b>-5 to 5</b></td><td><b>0.00 ± 0.14</b></td><td><b>62.61</b></td><td><b>0.32</b></td><td><b>14.10 ± 1.01</b></td><td><b>13.31 ± 1.04</b></td></tr>
  </tbody>
  <tbody>
    <tr><td colspan="8"><hr></td></tr>
  </tbody>
  <tbody>
    <tr><td rowspan="6">TRACE<br>(0 dB)</td><td>4-1</td><td>0</td><td>0.00 ± 0.10</td><td>82.20</td><td>8.24</td><td>14.29 ± 2.88</td><td>13.25 ± 3.29</td></tr>
    <tr><td>4-2</td><td>0</td><td>0.01 ± 0.15</td><td>87.76</td><td>10.65</td><td>15.17 ± 1.64</td><td>14.11 ± 2.53</td></tr>
    <tr><td>4-3</td><td>0</td><td>0.00 ± 0.15</td><td>76.65</td><td>4.70</td><td>11.77 ± 2.88</td><td>10.68 ± 3.27</td></tr>
    <tr><td>4-4</td><td>0</td><td>0.00 ± 0.15</td><td>76.39</td><td>4.77</td><td>11.11 ± 3.51</td><td>9.55 ± 4.26</td></tr>
    <tr><td>4-4</td><td>-5 to 5</td><td>0.00 ± 0.15</td><td>76.82</td><td>5.19</td><td>11.95 ± 3.52</td><td>10.75 ± 3.99</td></tr>
    <tr><td><b>Average</b></td><td><b>0</b></td><td><b>0.00 ± 0.14</b></td><td><b>80.75</b></td><td><b>7.09</b></td><td><b>13.08 ± 1.95</b></td><td><b>11.90 ± 2.14</b></td></tr>
  </tbody>
</table>

### Encoder AAD accuracy decides the Extractor AAD ceiling

AAD accuracy (%) on KUL, 5 s windows, for the stage-1 encoder of each split (`joint_KUL_SPARR_encoder_4-{1,2,3,4}mix`,
cosine rule on the audio, `eval_best_w5s`) and the TRACE extractor built on it (`tempFiLMfus`, `eval_best`). Both are
scored on the same 1152 windows per split (5 s hop). ± is the sample std across (subject, trial) recordings (16 per split, 72
windows each); the average row takes it over all 64 recordings.

<table>
  <thead>
    <tr><th rowspan="2">Split</th><th colspan="2">Val</th><th colspan="2">Test</th></tr>
    <tr><th>Encoder</th><th>Extractor</th><th>Encoder</th><th>Extractor</th></tr>
  </thead>
  <tbody>
    <tr><td>4-1</td><td>78.3</td><td>77.1</td><td>81.1</td><td>82.2</td></tr>
    <tr><td>4-2</td><td>75.2</td><td>76.2</td><td>84.5</td><td>87.8</td></tr>
    <tr><td>4-3</td><td>75.9</td><td>79.8</td><td>78.5</td><td>76.6</td></tr>
    <tr><td>4-4</td><td>76.0</td><td>72.7</td><td>78.0</td><td>76.4</td></tr>
    <tr><td><b>Average</b></td><td><b>76.3</b></td><td><b>76.4</b></td><td><b>80.5</b></td><td><b>80.8</b></td></tr>
  </tbody>
</table>

On test, the extractor stays within 3.3 points of its encoder on every split. It is not a strict upper bound: the
extractor is higher than the encoder in some cells. This is an observation over four splits with one run each.

## Fusion module Ablation

We test different kinds of fusion methods with our proposed fusion module Temporal FiLM

<p align="center"><img src="docs/figures/temporal_film_fusion.png" width="560" alt="Temporal FiLM fusion"></p>

**Test (4-1)mix**
| Fusion | AAD acc. (%) | Avg SI-SDR | SI-SDR att (correct) | SI-SDR int (wrong) |
|---|---|---|---|---|
| Linear | **83.1** | 7.50 | 12.38 | 11.03 |
| FiLM | 80.9 | 7.18 | 14.22 | 13.67 |
| Cross-attention | 80.6 | 7.25 | 13.38 | 12.13 |
| Temporal FiLM | 82.2 | **8.24** | **14.29** | 13.25 |

**Validation (4-1)mix**
| Fusion | AAD acc. (%) | Avg SI-SDR | SI-SDR att (correct) | SI-SDR int (wrong) |
|---|---|---|---|---|
| Linear | **78.7** | 5.89 | 12.32 | 11.27 |
| FiLM | 77.7 | 6.01 | 14.23 | 13.33 |
| Cross-attention | 72.6 | 4.32 | 13.33 | 12.40 |
| Temporal FiLM | 77.1 | **6.13** | **14.24** | 13.59 |

### 3. Specificity with the pair gate

Gated and ungated TRACE with the paired EEG on the test trials. Only the `4-1` split has both models evaluated.

<table>
  <thead>
    <tr><th>Models</th><th>Split</th><th>Test mixture SNR (dB)</th><th>AAD acc. (%)</th><th>Avg SI-SDR</th><th>SI-SDR att (correct)</th><th>SI-SDR int (wrong)</th></tr>
  </thead>
  <tbody>
    <tr><td>TRACE<br>(no gate)</td><td>4-1</td><td>0.00 ± 0.10</td><td>82.20</td><td>8.24</td><td>14.29 ± 2.88</td><td>13.25 ± 3.29</td></tr>
    <tr><td>TRACE<br>(gated)</td><td>4-1</td><td>0.00 ± 0.10</td><td>82.20</td><td>8.04</td><td>14.24 ± 2.99</td><td>13.05 ± 3.60</td></tr>
  </tbody>
</table>

**Ungated** (`tempFiLMfus`, no pair head, KUL `4-1mix` test, 1152 windows).

<p align="center"><img src="docs/figures/ungated_scatter_test_controls.png" width="1000" alt="Ungated extractor: paired, zero, noise and other-trial EEG"></p>

**Gated** (`tempFiLMfus`, soft gate, KUL `4-1mix` test, 1152 windows). 

<p align="center"><img src="docs/figures/gated_scatter_test_controls.png" width="1000" alt="Gated extractor: paired, zero, noise and other-trial EEG"></p>