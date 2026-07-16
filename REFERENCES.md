# References (web-verified)

Entries below were checked against publisher/arXiv records. A few fields marked
**[verify]** should be double-checked against the publisher before submission
(author lists / page numbers I was less than fully certain of).

## Self-supervised & label-free denoising (general)
- **Lehtinen, J., Munkberg, J., Hasselgren, J., Laine, S., Karras, T., Aittala, M., & Aila, T. (2018).** Noise2Noise: Learning image restoration without clean data. *Proc. 35th Int. Conf. on Machine Learning (ICML)*, PMLR 80, 4620–4631. arXiv:1803.04189.
- **Batson, J., & Royer, L. (2019).** Noise2Self: Blind denoising by self-supervision. *Proc. 36th Int. Conf. on Machine Learning (ICML)*, PMLR 97, 524–533.
- **Krull, A., Buchholz, T.-O., & Jug, F. (2019).** Noise2Void — learning denoising from single noisy images. *IEEE/CVF Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2129–2137.
- **Ronneberger, O., Fischer, P., & Brox, T. (2015).** U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*, 234–241. arXiv:1505.04597.

## Learned seismic / DAS denoising
- **Zhu, W., Mousavi, S. M., & Beroza, G. C. (2019).** Seismic signal denoising and decomposition using deep neural networks (DeepDenoiser). *IEEE Transactions on Geoscience and Remote Sensing*, 57(11), 9476–9488. doi:10.1109/TGRS.2019.2926772. arXiv:1811.02695.
- **van den Ende, M., Lior, I., Ampuero, J.-P., Sladen, A., Ferrari, A., & Richard, C. (2023).** A self-supervised deep learning approach for blind denoising and waveform coherence enhancement in distributed acoustic sensing data (jDAS). *IEEE Transactions on Neural Networks and Learning Systems*, 34(7), 3371–3384. (arXiv 2021: 2109.xxxx). **[verify arXiv id]**
- **Lapins, S., Butcher, A., Kendall, J.-M., Hudson, T. S., Stork, A. L., Werner, M. J., Gunning, J., & Brisbourne, A. M. (2024).** DAS-N2N: machine learning distributed acoustic sensing (DAS) signal denoising without clean data. *Geophysical Journal International*, 236(2), 1026–1041. doi:10.1093/gji/ggad460. arXiv:2304.08120.
- **Birnie, C., Ravasi, M., Liu, S., & Alkhalifah, T. (2021).** The potential of self-supervised networks for random noise suppression in seismic data. *Artificial Intelligence in Geosciences*, 2, 47–59. **[verify pages/doi]**
- **Saad, O. M., & Chen, Y. (2020).** Deep denoising autoencoder for seismic random noise attenuation. *Geophysics*, 85(4), V367–V376. **[verify]**
- **Saad, O. M., et al. (2022).** Unsupervised deep learning for single-channel earthquake data denoising and its applications in event detection and fully automatic location. *IEEE Transactions on Geoscience and Remote Sensing*, 60, 1–10. **[verify full author list]**
- **Saad, O. M., & Alkhalifah, T. (2026).** Distributed acoustic sensing denoising using a self-supervised conditional diffusion model. *Geophysical Prospecting*. doi:10.1111/1365-2478.70154.
- **Wang, H., & Zhang, J. (2023).** A deep learning approach for suppressing noise in livestream earthquake data from a large seismic network. *Geophysical Journal International*, 233, 1546–1559. **[verify]**
- **Heuel, J., & Friederich, W. (2022).** Suppression of wind turbine noise from seismological data using nonlinear thresholding and denoising autoencoder. *Journal of Seismology*, 26(5), 913–934.
- **Mousavi, S. M., Langston, C. A., & Horton, S. P. (2016).** Automatic microseismic denoising and onset detection using the synchrosqueezed continuous wavelet transform. *Geophysics*, 81(4), V341–V355.

## Detection & phase picking
- **Allen, R. V. (1978).** Automatic earthquake recognition and timing from single traces. *Bulletin of the Seismological Society of America*, 68(5), 1521–1532.
- **Withers, M., Aster, R., Young, C., Beiriger, J., Harris, M., Moore, S., & Trujillo, J. (1998).** A comparison of select trigger algorithms for automated global seismic phase and event detection. *Bulletin of the Seismological Society of America*, 88(1), 95–106. **[verify pages]**
- **Zhu, W., & Beroza, G. C. (2019).** PhaseNet: a deep-neural-network-based seismic arrival-time picking method. *Geophysical Journal International*, 216(1), 261–273. doi:10.1093/gji/ggy423.
- **Mousavi, S. M., Ellsworth, W. L., Zhu, W., Chuang, L. Y., & Beroza, G. C. (2020).** Earthquake transformer — an attentive deep-learning model for simultaneous earthquake detection and phase picking. *Nature Communications*, 11, 3952. doi:10.1038/s41467-020-17591-w.
- **Ross, Z. E., Meier, M.-A., Hauksson, E., & Heaton, T. H. (2018).** Generalized seismic phase detection with deep learning. *Bulletin of the Seismological Society of America*, 108(5A), 2894–2901.
- **Mousavi, S. M., Zhu, W., Sheng, Y., & Beroza, G. C. (2019).** CRED: A deep residual network of convolutional and recurrent units for earthquake signal detection. *Scientific Reports*, 9, 10267. doi:10.1038/s41598-019-45748-1.

## Dataset
- **Mousavi, S. M., Sheng, Y., Zhu, W., & Beroza, G. C. (2019).** STanford EArthquake Dataset (STEAD): A global data set of seismic signals for AI. *IEEE Access*, 7, 179464–179476. doi:10.1109/ACCESS.2019.2947848.

## Optimisation / architecture (optional, cite if needed)
- **Kingma, D. P., & Ba, J. (2015).** Adam: A method for stochastic optimization. *ICLR*. arXiv:1412.6980.
- **Loshchilov, I., & Hutter, F. (2019).** Decoupled weight decay regularization (AdamW). *ICLR*. arXiv:1711.05101.
- **Vaswani, A., et al. (2017).** Attention is all you need. *NeurIPS*, 5998–6008. (for axial attention lineage)
