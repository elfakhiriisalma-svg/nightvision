# Paired bootstrap, guided diffusion (Kaggle Version 6)

Output of `python -m nightvision_ml.stats per_image.json`, LOL-v2 Real_captured test (100 images), 25 DDIM steps, guide strength 0.8.

Paired bootstrap, 100 images, 10000 resamples, 95 % intervals.

| Method | PSNR | SSIM | LPIPS |
|---|---|---|---|
| input | 9.718 [9.352, 10.091] | 0.196 [0.175, 0.218] | 0.519 [0.492, 0.548] |
| gamma | 18.928 [18.457, 19.393] | 0.643 [0.617, 0.669] | 0.414 [0.375, 0.456] |
| clahe | 12.299 [11.734, 12.883] | 0.477 [0.446, 0.508] | 0.420 [0.390, 0.450] |
| diffusion_a_guided | 20.755 [20.165, 21.333] | 0.846 [0.835, 0.856] | 0.162 [0.152, 0.172] |
| diffusion_b_guided | 20.732 [20.144, 21.310] | 0.847 [0.837, 0.857] | 0.166 [0.155, 0.177] |
| diffusion_c_guided | 20.840 [20.243, 21.428] | 0.851 [0.841, 0.861] | 0.155 [0.145, 0.165] |

Mean paired difference a - b (PSNR/SSIM: positive favours a; LPIPS: negative favours a). `*` = interval excludes 0.

| a vs b | PSNR | SSIM | LPIPS |
|---|---|---|---|
| input vs gamma | -9.210 [-9.831, -8.564]* | -0.447 [-0.462, -0.432]* | +0.105 [+0.080, +0.129]* |
| input vs clahe | -2.580 [-2.846, -2.337]* | -0.281 [-0.297, -0.264]* | +0.100 [+0.089, +0.110]* |
| input vs diffusion_a_guided | -11.036 [-11.781, -10.260]* | -0.650 [-0.670, -0.628]* | +0.357 [+0.335, +0.379]* |
| input vs diffusion_b_guided | -11.014 [-11.760, -10.237]* | -0.651 [-0.673, -0.629]* | +0.354 [+0.331, +0.376]* |
| input vs diffusion_c_guided | -11.122 [-11.877, -10.334]* | -0.655 [-0.677, -0.633]* | +0.365 [+0.342, +0.387]* |
| gamma vs clahe | +6.629 [+5.856, +7.376]* | +0.166 [+0.144, +0.188]* | -0.006 [-0.032, +0.021] |
| gamma vs diffusion_a_guided | -1.827 [-2.126, -1.541]* | -0.203 [-0.225, -0.180]* | +0.252 [+0.219, +0.286]* |
| gamma vs diffusion_b_guided | -1.804 [-2.107, -1.517]* | -0.204 [-0.228, -0.181]* | +0.248 [+0.215, +0.283]* |
| gamma vs diffusion_c_guided | -1.912 [-2.228, -1.614]* | -0.208 [-0.232, -0.185]* | +0.260 [+0.226, +0.294]* |
| clahe vs diffusion_a_guided | -8.456 [-9.350, -7.523]* | -0.369 [-0.400, -0.337]* | +0.258 [+0.233, +0.282]* |
| clahe vs diffusion_b_guided | -8.434 [-9.326, -7.500]* | -0.371 [-0.403, -0.338]* | +0.254 [+0.228, +0.279]* |
| clahe vs diffusion_c_guided | -8.542 [-9.446, -7.599]* | -0.375 [-0.407, -0.342]* | +0.265 [+0.240, +0.290]* |
| diffusion_a_guided vs diffusion_b_guided | +0.022 [+0.012, +0.033]* | -0.002 [-0.003, +0.000] | -0.004 [-0.006, -0.002]* |
| diffusion_a_guided vs diffusion_c_guided | -0.086 [-0.104, -0.069]* | -0.006 [-0.007, -0.004]* | +0.007 [+0.006, +0.009]* |
| diffusion_b_guided vs diffusion_c_guided | -0.108 [-0.127, -0.090]* | -0.004 [-0.005, -0.003]* | +0.011 [+0.009, +0.013]* |
