# Security and safety

## Not for clinical use

zuna-p150 is research software. It is **not a medical device** and is **not for diagnosis, treatment, or any
clinical decision**. Its outputs have not been validated for clinical use. Reconstructed EEG channels are imputed
data, and their quality here is poor (see the README). Do not use them to care for a patient.

## Reporting a security vulnerability

Report a vulnerability privately through GitHub: open the repository's **Security** tab and choose **Report a
vulnerability**. Please do not open a public issue for a vulnerability. Include the version or commit, the steps to
reproduce, and the impact you expect.

Examples: a crafted EDF file that crashes the reader, or code execution through a loaded file.

## Reporting a wrong or unsafe output

A wrong output is a bug, not a vulnerability. Open a public issue with the input (a public recording only), whether it
ran on a CPU or on the card, and the output you expected. **Never attach patient data.**

## Supported versions

Only the latest release receives fixes.
