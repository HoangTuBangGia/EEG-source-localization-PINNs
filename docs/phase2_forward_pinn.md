# Phase 2: Bài toán thuận EEG bằng PINN trong mô hình đầu hình cầu

## Tài liệu kỹ thuật chi tiết

---

## Mục lục

1. [Tổng quan bài toán](#1-tổng-quan-bài-toán)
2. [Cơ sở vật lý và toán học](#2-cơ-sở-vật-lý-và-toán-học)
3. [Nghiệm giải tích (Analytical Solution)](#3-nghiệm-giải-tích-analytical-solution)
4. [Sinh dữ liệu mô phỏng](#4-sinh-dữ-liệu-mô-phỏng)
5. [Physics-Informed Neural Network (PINN)](#5-physics-informed-neural-network-pinn)
6. [Quá trình phát triển và các bài học](#6-quá-trình-phát-triển-và-các-bài-học)
7. [Metrics đánh giá](#7-metrics-đánh-giá)
8. [Kết quả thực nghiệm](#8-kết-quả-thực-nghiệm)
9. [Cấu trúc mã nguồn](#9-cấu-trúc-mã-nguồn)
10. [Tài liệu tham khảo](#10-tài-liệu-tham-khảo)

---

## 1. Tổng quan bài toán

### 1.1 Bài toán thuận EEG (EEG Forward Problem)

**Đầu vào:**
- Vị trí nguồn lưỡng cực (dipole) trong não: $\mathbf{r}_0 = (x_0, y_0, z_0)$
- Mô-men lưỡng cực: $\mathbf{q} = (q_x, q_y, q_z)$ (đơn vị: A·m)
- Mô hình hình học đầu (3 lớp hình cầu đồng tâm)

**Đầu ra:**
- Điện thế trên bề mặt da đầu (scalp) tại các vị trí đặt điện cực: $\phi(\mathbf{r})$ (đơn vị: Volt)

**Ý nghĩa:** Bài toán thuận cho phép tính điện thế EEG trên da đầu khi biết nguồn hoạt động điện trong não. Đây là nền tảng để giải bài toán ngược (xác định vị trí nguồn từ tín hiệu EEG đo được).

### 1.2 Mô hình đầu hình cầu 3 lớp

Mô hình sử dụng 3 lớp đồng tâm đại diện cho cấu trúc giải phẫu của đầu:

| Lớp | Mô | Bán kính $r_k$ | Độ dẫn $\sigma_k$ (S/m) |
|-----|------|-----------------|--------------------------|
| 1 (trong cùng) | Não (Brain) | 0.87 | 0.33 |
| 2 (giữa) | Xương sọ (Skull) | 0.92 | 0.0042 |
| 3 (ngoài cùng) | Da đầu (Scalp) | 1.00 | 0.33 |

> **Lưu ý:** Bán kính được chuẩn hóa (normalize) sao cho lớp ngoài cùng có $r_K = 1.0$. Tỷ lệ độ dẫn não/sọ ≈ 80:1, đây là đặc điểm quan trọng nhất vì xương sọ hoạt động như một lớp cách điện, suy giảm tín hiệu rất mạnh (~33 lần so với mô hình đồng nhất).

---

## 2. Cơ sở vật lý và toán học

### 2.1 Phương trình Maxwell chuẩn tĩnh (Quasi-static)

Trong dải tần số EEG (1-100 Hz), bước sóng điện từ (~3000 km) >> kích thước đầu (~0.2 m), nên ta bỏ qua các hiệu ứng truyền sóng và sử dụng xấp xỉ **chuẩn tĩnh** (quasi-static):

$$\nabla \times \mathbf{E} \approx 0 \quad \Rightarrow \quad \mathbf{E} = -\nabla \phi$$

### 2.2 Phương trình Poisson cho điện thế

Từ phương trình liên tục dòng điện:

$$\nabla \cdot \mathbf{J} = 0$$

trong đó tổng mật độ dòng $\mathbf{J} = \mathbf{J}_p + \mathbf{J}_v$ gồm:
- $\mathbf{J}_p$: dòng sơ cấp (primary current) — nguồn sinh học trong não
- $\mathbf{J}_v = \sigma \mathbf{E} = -\sigma \nabla \phi$: dòng thể tích (volume current) — dòng ohmic

Ta được phương trình chủ đạo (**governing PDE**):

$$\boxed{\nabla \cdot (\sigma \nabla \phi) = \nabla \cdot \mathbf{J}_p}$$

### 2.3 Mô hình nguồn lưỡng cực (Current Dipole)

Nguồn sơ cấp được mô hình hóa bằng một **lưỡng cực dòng điện** (current dipole) — đại diện cho hoạt động điện tổng hợp của hàng nghìn tế bào hình tháp (pyramidal neurons) được đồng bộ hóa:

$$\mathbf{J}_p(\mathbf{r}) = \mathbf{q} \cdot \delta(\mathbf{r} - \mathbf{r}_0)$$

trong đó:
- $\mathbf{q}$: vector mô-men lưỡng cực (A·m), thường có biên độ $10^{-7}$ ~ $10^{-5}$ A·m
- $\mathbf{r}_0$: vị trí lưỡng cực trong não ($|\mathbf{r}_0| < r_1 = 0.87$)
- $\delta$: hàm delta Dirac

### 2.4 Hệ phương trình cho mô hình nhiều lớp

Vì $\sigma$ không đổi trong mỗi lớp, phương trình trong từng vùng trở thành:

$$\nabla^2 \phi_k = 0 \quad \text{(Laplace)} \qquad k = 1, 2, \ldots, K$$

(ngoại trừ tại vị trí nguồn trong lớp 1).

**Điều kiện biên tại mỗi mặt phân cách** ($r = r_k$, $k = 1, \ldots, K-1$):

1. **Liên tục điện thế** (potential continuity):
$$\phi_k(r_k, \theta, \varphi) = \phi_{k+1}(r_k, \theta, \varphi)$$

2. **Liên tục dòng pháp tuyến** (normal current continuity):
$$\sigma_k \frac{\partial \phi_k}{\partial r}\bigg|_{r=r_k} = \sigma_{k+1} \frac{\partial \phi_{k+1}}{\partial r}\bigg|_{r=r_k}$$

**Điều kiện biên ngoài cùng** ($r = r_K$): dòng pháp tuyến bằng 0 (đầu nằm trong không khí, $\sigma_{air} = 0$):

$$\sigma_K \frac{\partial \phi_K}{\partial r}\bigg|_{r=r_K} = 0 \quad \Leftrightarrow \quad \frac{\partial \phi_K}{\partial n} = 0 \text{ (Neumann BC)}$$

**Điều kiện chính quy tại gốc:** $\phi$ hữu hạn khi $r \to 0$.

---

## 3. Nghiệm giải tích (Analytical Solution)

### 3.1 Phương pháp khai triển chuỗi Legendre

Nhờ tính đối xứng cầu, ta khai triển điện thế theo **hàm điều hòa cầu** (spherical harmonics). Đối với nguồn lưỡng cực, nghiệm có dạng chuỗi vô hạn:

$$\phi(\mathbf{r}) = \phi_{rad}(\mathbf{r}) + \phi_{tan}(\mathbf{r})$$

**Thành phần hướng tâm** (radial):

$$\phi_{rad}(\theta) = \frac{q_{rad}}{4\pi \sigma_K r_K^2} \sum_{n=1}^{N_{max}} \frac{(2n+1)^2 \cdot n}{D_n} \left(\frac{r_0}{r_K}\right)^{n-1} P_n(\cos\theta)$$

**Thành phần tiếp tuyến** (tangential):

$$\phi_{tan}(\theta, \alpha) = \frac{q_{tan}}{4\pi \sigma_K r_K^2} \sum_{n=1}^{N_{max}} \frac{(2n+1)^2}{n \cdot D_n} \left(\frac{r_0}{r_K}\right)^{n-1} P_n^1(\cos\theta) \cos\alpha$$

trong đó:
- $q_{rad} = \mathbf{q} \cdot \hat{\mathbf{r}}_0$: thành phần hướng tâm của mô-men
- $q_{tan} = |\mathbf{q} - q_{rad}\hat{\mathbf{r}}_0|$: thành phần tiếp tuyến
- $P_n(\cos\theta)$: đa thức Legendre bậc $n$
- $P_n^1(\cos\theta)$: hàm Legendre liên kết (associated Legendre function), bậc $n$, order $m=1$
- $\theta$: góc giữa vị trí lưỡng cực và điện cực
- $\alpha$: góc phương vị của điện cực trong mặt phẳng tiếp tuyến
- $D_n$: hệ số truyền (transfer coefficient) — mã hóa sự suy giảm qua các lớp
- $N_{max} = 80$: bậc cắt chuỗi (truncation order)

### 3.2 Ma trận truyền (Transfer Matrix) — Phương pháp Zhang (1995)

Để tính hệ số $D_n$, ta sử dụng phương pháp **ma trận truyền** 2×2 cho mỗi bậc $n$.

Tại mỗi mặt phân cách $k$ ($k = 1, \ldots, K-1$), ma trận truyền:

$$\mathbf{M}_k(n) = \frac{1}{(2n+1)\sigma_{k+1}} \begin{pmatrix} n\sigma_k + (n+1)\sigma_{k+1} & (n+1)(\sigma_k - \sigma_{k+1}) / r_k^{2n+1} \\ n(\sigma_{k+1} - \sigma_k) r_k^{2n+1} & (n+1)\sigma_{k+1} + n\sigma_k \end{pmatrix}$$

Ma trận truyền tổng hợp là tích của các ma trận từng lớp:

$$\mathbf{T}(n) = \mathbf{M}_{K-1}(n) \cdots \mathbf{M}_1(n) = \begin{pmatrix} T_{11} & T_{12} \\ T_{21} & T_{22} \end{pmatrix}$$

Do điều kiện chính quy tại gốc ($B_1 = 0$), hệ số truyền:

$$D_n = T_{11}(n) + T_{21}(n)$$

### 3.3 Phân rã mô-men lưỡng cực

Mô-men lưỡng cực $\mathbf{q}$ được phân rã thành hai thành phần:

```
q_rad = q · r̂₀           (hướng tâm — radial)
q_tan = |q - q_rad · r̂₀|  (tiếp tuyến — tangential)
```

Trong đó $\hat{\mathbf{r}}_0 = \mathbf{r}_0 / |\mathbf{r}_0|$ là vector đơn vị hướng tâm tại vị trí nguồn.

Góc $\alpha$ (azimuthal) được tính bằng phép chiếu:
$$\cos\alpha_i = \hat{\mathbf{r}}_i \cdot \hat{\mathbf{e}}_{tan}$$

trong đó $\hat{\mathbf{e}}_{tan} = (\mathbf{q} - q_{rad}\hat{\mathbf{r}}_0) / q_{tan}$.

### 3.4 Quy ước hàm Legendre liên kết

`scipy.special.lpmv(1, n, x)` trả về $P_n^1(x)$ **kèm pha Condon-Shortley** $(-1)^m$. Với $m = 1$, kết quả bị đổi dấu so với quy ước dương. Mã nguồn đảo dấu `Pn1 = -Pn1` để sử dụng đúng quy ước:

$$P_n^1(\cos\theta) \quad \text{(quy ước dương, không có } (-1)^m\text{)}$$

### 3.5 Kiểm chứng tính nhất quán vật lý

Bốn bài test kiểm tra tính đúng đắn vật lý của nghiệm giải tích:

| Test | Mô tả | Kỳ vọng | Kết quả |
|------|--------|---------|---------|
| 1 | Lưỡng cực hướng tâm tại (0,0,0.7) | Điện thế cực đại gần cực $z = 1$ | ✅ |
| 2 | Lưỡng cực tiếp tuyến | Mẫu hai cực (bipolar) đối xứng | ✅ |
| 3 | Nguồn nông vs sâu | Tín hiệu nguồn nông > nguồn sâu | ✅ |
| 4 | Suy giảm do sọ | Tỷ lệ điện thế (heterogeneous/homogeneous) ≈ 0.03 | ✅ |

---

## 4. Sinh dữ liệu mô phỏng

### 4.1 Lấy mẫu vị trí lưỡng cực — Phân bố đều trong thể tích

Để đảm bảo phân bố **đều** (uniform) trong thể tích hình cầu, không thể lấy mẫu $r$ trực tiếp từ phân bố đều (vì sẽ tập trung quá nhiều ở tâm). Thay vào đó:

$$r = \left(U(r_{min}^3, r_{max}^3)\right)^{1/3}$$

trong đó $U(a, b)$ là phân bố đều trên $[a, b]$, $r_{min} = 0.2$, $r_{max} = 0.85$.

Hướng $(\theta, \varphi)$ được lấy mẫu đều trên mặt cầu:
$$\theta = \arccos(1 - 2U(0,1)), \qquad \varphi = U(0, 2\pi)$$

### 4.2 Lấy mẫu mô-men lưỡng cực — Biên độ log-uniform

Biên độ lưỡng cực trải rộng nhiều bậc ($10^{-7}$ ~ $10^{-5}$ A·m), nên sử dụng phân bố **log-uniform**:

$$|\mathbf{q}| = 10^{U(\log_{10}(10^{-7}), \log_{10}(10^{-5}))}$$

Hướng của mô-men: lấy mẫu vector từ phân bố Gaussian chuẩn $\mathcal{N}(0, I_3)$ rồi chuẩn hóa. Đây là phương pháp tiêu chuẩn để tạo hướng đều trên mặt cầu.

### 4.3 Bố trí điện cực — Xoắn ốc Fibonacci

Điện cực được phân bố **gần đều** trên mặt cầu bằng phương pháp **Fibonacci spiral** (lattice):

$$\theta_i = \arccos\left(1 - \frac{2(i + 0.5)}{N}\right), \qquad \varphi_i = \frac{2\pi i}{\Phi}$$

trong đó $\Phi = \frac{1 + \sqrt{5}}{2} \approx 1.618$ là tỷ lệ vàng (golden ratio), $N = 32$ là số điện cực.

Phiên bản `generate_electrode_positions_upper()` chỉ giữ lại điện cực ở bán cầu trên ($z > -0.1r_K$), tương tự như mũ EEG thực tế.

### 4.4 Thêm nhiễu — Mô hình nhiễu Gauss

Nhiễu được thêm theo SNR (Signal-to-Noise Ratio) chỉ định:

$$\phi_{noisy} = \phi_{clean} + \sigma_{noise} \cdot \mathcal{N}(0, 1)$$

$$\sigma_{noise} = \frac{\|\phi_{clean}\|}{10^{SNR_{dB}/20}}$$

Các mức SNR: 5 dB, 10 dB, 20 dB, 40 dB — từ nhiễu mạnh đến nhiễu nhẹ.

### 4.5 Thông số dataset

| Thông số | Giá trị |
|----------|---------|
| Số mẫu huấn luyện | 1000 |
| Số mẫu kiểm tra | 200 |
| Số điện cực | 32 |
| Bán kính lưỡng cực | [0.2, 0.85] |
| Biên độ mô-men | [$10^{-7}$, $10^{-5}$] A·m |
| Dải điện thế (clean) | [$-7.19 \times 10^{-4}$, $2.15 \times 10^{-4}$] V |
| Định dạng lưu trữ | `.npz` (NumPy compressed) |
| Seed ngẫu nhiên | 42 |

---

## 5. Physics-Informed Neural Network (PINN)

### 5.1 Khái niệm PINN

**Physics-Informed Neural Network** (Raissi et al., 2019) là mạng nơ-ron nhân tạo được huấn luyện không chỉ bằng dữ liệu mà còn bằng các **điều kiện ràng buộc vật lý** (physical constraints) được nhúng trực tiếp vào hàm mất mát (loss function).

Ý tưởng cốt lõi: sử dụng **automatic differentiation** (đạo hàm tự động) của framework deep learning (PyTorch) để tính các đạo hàm riêng của mạng đối với đầu vào, rồi áp đặt rằng chúng phải thỏa mãn PDE.

### 5.2 Kiến trúc: Multi-Network (một mạng con cho mỗi lớp)

Do độ dẫn $\sigma$ **gián đoạn** giữa các lớp → đạo hàm $\partial\phi/\partial r$ cũng gián đoạn tại mặt phân cách. Một mạng đơn không thể biểu diễn sự gián đoạn này. Giải pháp: dùng **K mạng con riêng biệt**, mỗi mạng ứng với một lớp:

```
Lớp 1 (Não):    φ₁(x,y,z) = SubNet₁(x,y,z)     (0 < r ≤ 0.87)
Lớp 2 (Sọ):     φ₂(x,y,z) = SubNet₂(x,y,z)     (0.87 < r ≤ 0.92)
Lớp 3 (Da đầu): φ₃(x,y,z) = SubNet₃(x,y,z)     (0.92 < r ≤ 1.00)
```

### 5.3 Kiến trúc SubNet (MLP)

Mỗi SubNet là một **Multi-Layer Perceptron** (MLP):

```
Input (3) → Linear(3, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 1) → Output
```

| Thông số | Giá trị |
|----------|---------|
| Kích thước đầu vào | 3 (x, y, z) |
| Số lớp ẩn | 3 |
| Kích thước mỗi lớp ẩn | 64 |
| Hàm kích hoạt | Tanh |
| Khởi tạo trọng số | Xavier Normal |
| Kích thước đầu ra | 1 (điện thế chuẩn hóa) |

**Tại sao dùng Tanh?** Hàm Tanh liên tục, khả vi vô hạn ($C^\infty$), cần thiết cho PINN vì ta phải tính đạo hàm bậc 2 (Laplacian) qua automatic differentiation. ReLU không phù hợp vì đạo hàm bậc 2 bằng 0 hoặc undefined.

**Khởi tạo Xavier Normal:** Giúp đảm bảo phương sai của tín hiệu không bùng nổ hoặc triệt tiêu khi lan truyền qua nhiều lớp. Với hàm Tanh, Xavier cho kết quả tốt hơn so với khởi tạo mặc định.

### 5.4 Hàm mất mát (Loss Function)

Tổng loss gồm 4 thành phần:

$$\boxed{\mathcal{L} = w_{pde}\mathcal{L}_{pde} + w_{pot}\mathcal{L}_{pot} + w_{flux}\mathcal{L}_{flux} + w_{data}\mathcal{L}_{data}}$$

#### 5.4.1 PDE Loss — Phương trình Laplace

Trong mỗi lớp (trừ vị trí nguồn), $\sigma_k$ không đổi nên:
$$\nabla \cdot (\sigma_k \nabla \phi_k) = \sigma_k \nabla^2 \phi_k = 0 \quad \Rightarrow \quad \nabla^2 \phi_k = 0$$

$$\mathcal{L}_{pde} = \frac{1}{K} \sum_{k=1}^{K} \frac{1}{N_{int}^{(k)}} \sum_{i=1}^{N_{int}^{(k)}} \left(\nabla^2 \hat{\phi}_k(\mathbf{r}_i)\right)^2$$

**Laplacian** được tính bằng automatic differentiation:
$$\nabla^2 f = \frac{\partial^2 f}{\partial x^2} + \frac{\partial^2 f}{\partial y^2} + \frac{\partial^2 f}{\partial z^2}$$

```python
def _laplacian(y, x):
    g = torch.autograd.grad(y, x, create_graph=True)[0]  # gradient ∇f
    lap = 0
    for i in range(3):  # vòng lặp trên x, y, z
        gi = torch.autograd.grad(g[:, i], x, create_graph=True)[0][:, i]  # ∂²f/∂xᵢ²
        lap = lap + gi
    return lap
```

#### 5.4.2 Interface BC Loss — Liên tục điện thế

$$\mathcal{L}_{pot} = \sum_{k=1}^{K-1} \frac{1}{N_{bc}^{(k)}} \sum_{i=1}^{N_{bc}^{(k)}} \left(\hat{\phi}_k(\mathbf{r}_i) - \hat{\phi}_{k+1}(\mathbf{r}_i)\right)^2$$

#### 5.4.3 Interface BC Loss — Liên tục dòng pháp tuyến

$$\mathcal{L}_{flux} = \sum_{k=1}^{K-1} \frac{1}{N_{bc}^{(k)}} \sum_{i=1}^{N_{bc}^{(k)}} \left(\sigma_k \frac{\partial \hat{\phi}_k}{\partial r}\bigg|_{\mathbf{r}_i} - \sigma_{k+1} \frac{\partial \hat{\phi}_{k+1}}{\partial r}\bigg|_{\mathbf{r}_i}\right)^2$$

cộng thêm Neumann BC ngoài cùng:

$$+ \frac{1}{N_{bc}^{(K)}} \sum_{i=1}^{N_{bc}^{(K)}} \left(\frac{\partial \hat{\phi}_K}{\partial r}\bigg|_{\mathbf{r}_i}\right)^2$$

**Đạo hàm hướng tâm** (radial derivative):
$$\frac{\partial \phi}{\partial r} = \nabla \phi \cdot \hat{\mathbf{r}} = \frac{1}{r}(\nabla \phi \cdot \mathbf{r})$$

```python
def _radial_deriv(y, x):
    g = _grad(y, x)                                    # ∇φ
    r = torch.norm(x, dim=1, keepdim=True).clamp(1e-8) # |r|
    return (g * x / r).sum(dim=1, keepdim=True)         # ∇φ · r̂
```

#### 5.4.4 Data Loss — Khớp dữ liệu điện cực

$$\mathcal{L}_{data} = \frac{1}{N_{elec}} \sum_{i=1}^{N_{elec}} \left(\hat{\phi}_K(\mathbf{r}_i^{elec}) - \tilde{\phi}_i\right)^2$$

trong đó $\tilde{\phi}_i$ là điện thế from nghiệm giải tích (ground truth) tại điện cực thứ $i$.

### 5.5 Trọng số và cân bằng Loss

| Loss | Trọng số | Vai trò |
|------|----------|---------|
| $\mathcal{L}_{pde}$ | $w_{pde} = 0.1$ | Ràng buộc vật lý (regularization) |
| $\mathcal{L}_{pot}$ | $w_{pot} = 1.0$ | Liên tục điện thế |
| $\mathcal{L}_{flux}$ | $w_{flux} = 1.0$ | Liên tục dòng |
| $\mathcal{L}_{data}$ | $w_{data} = 100.0$ | Khớp dữ liệu (dominant) |

**Triết lý thiết kế:** Data loss chiếm ưu thế ($w_{data} = 100$) vì:
1. Ta **có** dữ liệu chính xác từ nghiệm giải tích → tận dụng tối đa
2. Physics losses ($\mathcal{L}_{pde}$, $\mathcal{L}_{pot}$, $\mathcal{L}_{flux}$) đóng vai trò **regularization** — giúp mạng tổng quát hóa (generalize) tốt hơn tại các điểm không có dữ liệu
3. Trong thực tế, nếu chỉ dùng physics loss mà không có data, PINN rất khó hội tụ cho bài toán này (xem Phần 6)

### 5.6 Chuẩn hóa điện thế (Normalization)

Điện thế EEG có giá trị rất nhỏ (cỡ $10^{-7}$ ~ $10^{-4}$ V). Nếu train trực tiếp, gradient sẽ rất nhỏ và mạng khó học. Giải pháp: **chuẩn hóa** bằng giá trị tuyệt đối lớn nhất:

$$\tilde{\phi} = \frac{\phi}{\phi_{scale}}, \qquad \phi_{scale} = \max_i |\phi_i|$$

Mạng dự đoán $\tilde{\phi}$ (giá trị nằm trong $[-1, 1]$). Khi inference, nhân ngược lại:

$$\hat{\phi} = \hat{\tilde{\phi}} \cdot \phi_{scale}$$

### 5.7 Lấy mẫu điểm huấn luyện

Trong mỗi epoch, lấy mẫu ngẫu nhiên các điểm:

| Loại | Số lượng/lớp | Phương pháp |
|------|-------------|-------------|
| Interior (trong lớp) | ~1000 | Volume-uniform ($r^{1/3}$) |
| Boundary (mặt phân cách) | ~300 | Uniform trên mặt cầu |

**Kỹ thuật lấy mẫu:** Tái lấy mẫu (resample) điểm collocation sau **mỗi epoch** để tránh overfitting trên một tập cố định, tương đương với **stochastic collocation**.

### 5.8 Kỹ thuật Tối ưu hóa

| Thông số | Giá trị | Giải thích |
|----------|---------|------------|
| Optimizer | Adam | Adaptive learning rate, phổ biến cho PINN |
| Learning rate | $10^{-3}$ (khởi đầu) | Giá trị tiêu chuẩn cho Adam |
| LR Scheduler | CosineAnnealingLR | Giảm LR dần theo hình cosine, $T_{max}=5000$, $\eta_{min}=10^{-6}$ |
| Gradient clipping | max_norm = 1.0 | Ngăn gradient bùng nổ, ổn định huấn luyện |
| Số epochs | 5000 | Đủ để hội tụ với scheduler |

**CosineAnnealingLR:**
$$\eta_t = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min})\left(1 + \cos\left(\frac{t \pi}{T_{max}}\right)\right)$$

LR giảm từ $10^{-3}$ → $10^{-6}$ theo đường cosine, cho phép exploration ở đầu và fine-tuning ở cuối.

### 5.9 Dự đoán (Predict)

Khi predict, mỗi điểm $(x, y, z)$ được phân loại vào lớp tương ứng dựa trên $r = \sqrt{x^2 + y^2 + z^2}$:

```
if r ∈ [0, r₁]:       dùng SubNet₁
if r ∈ (r₁, r₂]:      dùng SubNet₂  
if r ∈ (r₂, r₃+ε]:    dùng SubNet₃    (ε = 10⁻⁶ cho boundary tolerance)
```

> **Boundary tolerance (+$10^{-6}$):** Điện cực có $r = r_K = 1.0$ chính xác. Do sai số floating-point, chúng có thể nằm ngoài mask `r <= r_K`. Thêm tolerance nhỏ $\varepsilon = 10^{-6}$ đảm bảo điện cực luôn được phân loại đúng vào lớp ngoài cùng.

---

## 6. Quá trình phát triển và các bài học

### 6.1 Phiên bản 1: Single Network + φ_∞ Decomposition

**Ý tưởng (lý thuyết):** Phân rã tổng điện thế thành:
$$\phi = \phi_\infty + \phi_{corr}$$

- $\phi_\infty$: nghiệm trong môi trường vô hạn đồng nhất (biết chính xác, dạng giải tích)
- $\phi_{corr}$: phần hiệu chỉnh do các lớp (mạng nơ-ron dự đoán)

$\phi_\infty$ cho lưỡng cực tại $\mathbf{r}_0$ với mô-men $\mathbf{q}$:

$$\phi_\infty(\mathbf{r}) = \frac{1}{4\pi\sigma_1} \frac{\mathbf{q} \cdot (\mathbf{r} - \mathbf{r}_0)}{|\mathbf{r} - \mathbf{r}_0|^3}$$

**Kết quả:** RE = **75,394%** — thất bại hoàn toàn.

**Nguyên nhân:** Một mạng đơn (single network) không thể biểu diễn sự gián đoạn của $\partial\phi/\partial r$ tại các mặt phân cách. Mạng tạo ra nghiệm trơn (smooth) bất chấp BCs.

### 6.2 Phiên bản 2: Multi-Network + φ_∞ Decomposition

**Cải tiến:** Dùng K mạng con (multi-network) để xử lý gián đoạn.

**Kết quả:** RE = **33,349%** — vẫn thất bại.

**Nguyên nhân:** 
- $\phi_\infty$ có biên độ hoàn toàn sai lệch so với $\phi$ thực trong mô hình có sọ. Xương sọ suy giảm tín hiệu ~33x, nhưng $\phi_\infty$ không biết điều này.
- Mạng phải học $\phi_{corr}$ lớn hơn cả $\phi_\infty$ → bài toán ill-conditioned
- `.detach()` trong BC loss ngăn gradient truyền ngược đến mạng ngoài (bug)

### 6.3 Phiên bản 3: Direct Data-Driven (THÀNH CÔNG)

**Thay đổi căn bản:**
1. **Bỏ hoàn toàn** $\phi_\infty$ decomposition
2. Mạng **trực tiếp** dự đoán $\phi$ (chuẩn hóa)
3. Data loss **chiếm ưu thế** ($w_{data} = 100$), physics losses là regularization
4. Sửa bug `.detach()` trong BC loss

**Kết quả:** RE = **3.09%**, Correlation = **0.9997** — thành công.

### 6.4 Bài học rút ra

| Vấn đề | Bài học |
|--------|---------|
| φ_∞ decomposition | Không hiệu quả khi geometry thay đổi biên độ nghiệm drastic (sọ suy giảm 33x). Decomposition chỉ tốt khi $\phi_{corr} \ll \phi_\infty$ |
| Single vs Multi-network | **Phải** dùng multi-network khi σ gián đoạn — một mạng không biểu diễn được gián đoạn đạo hàm |
| Data vs Physics | Đối với bài toán EEG forward, data-driven + physics reg hiệu quả hơn pure-physics PINN |
| Normalization | **Bắt buộc** chuẩn hóa cho giá trị rất nhỏ ($10^{-7}$ V) |
| Gradient flow | Kiểm tra `.detach()` cẩn thận — nó cắt đứt gradient computation graph |

---

## 7. Metrics đánh giá

### 7.1 Relative Error (RE)

$$RE = \frac{\|\hat{\phi} - \phi\|_2}{\|\phi\|_2}$$

Đo sai lệch tổng thể (cả biên độ và pattern). RE < 5% → tốt, RE < 10% → chấp nhận được.

### 7.2 Relative Difference Measure (RDM)

$$RDM = \left\|\frac{\hat{\phi}}{\|\hat{\phi}\|} - \frac{\phi}{\|\phi\|}\right\|_2$$

Đo sự giống nhau về **dạng topo** (topographic pattern), không phụ thuộc biên độ. RDM = 0 → pattern hoàn hảo.

### 7.3 Magnitude Ratio (MAG)

$$MAG = \frac{\|\hat{\phi}\|_2}{\|\phi\|_2}$$

Đo tỷ lệ biên độ. MAG = 1 → biên độ hoàn hảo.

### 7.4 Correlation Coefficient

$$\rho = \frac{\sum(\hat{\phi}_i - \bar{\hat{\phi}})(\phi_i - \bar{\phi})}{\sqrt{\sum(\hat{\phi}_i - \bar{\hat{\phi}})^2 \sum(\phi_i - \bar{\phi})^2}}$$

Tương quan Pearson. $\rho = 1$ → tương quan hoàn hảo.

---

## 8. Kết quả thực nghiệm

### 8.1 Cấu hình kiểm tra

4 cấu hình lưỡng cực đại diện cho các trường hợp phổ biến:

| Cấu hình | Vị trí $\mathbf{r}_0$ | Mô-men $\mathbf{q}$ (A·m) | Đặc điểm |
|----------|----------------------|---------------------------|----------|
| radial_shallow | (0, 0, 0.75) | (0, 0, $10^{-6}$) | Hướng tâm, gần bề mặt |
| radial_deep | (0, 0, 0.35) | (0, 0, $10^{-6}$) | Hướng tâm, sâu trong não |
| tangential | (0, 0, 0.7) | ($10^{-6}$, 0, 0) | Tiếp tuyến thuần túy |
| oblique | (0.3, 0.4, 0.5) | ($5\times10^{-7}$, $3\times10^{-7}$, $7\times10^{-7}$) | Nghiêng, off-axis |

### 8.2 Kết quả

| Cấu hình | RE (%) | RDM | MAG | Correlation |
|----------|--------|-----|-----|-------------|
| radial_shallow | **1.35** | 0.0112 | 0.9924 | 0.999933 |
| radial_deep | **2.09** | 0.0159 | 0.9863 | 0.999874 |
| tangential | **1.17** | 0.0089 | 0.9924 | 0.999960 |
| oblique | **2.71** | 0.0229 | 0.9852 | 0.999711 |

### 8.3 Hình ảnh kết quả

#### 8.3.1 Radial Shallow ($r_0 = 0.75$)

**Quá trình hội tụ loss:**

![Loss Convergence — Radial Shallow](../results/forward_pinn/loss_convergence_radial_shallow.png)

**So sánh điện thế PINN vs Analytical:**

![Potential Comparison — Radial Shallow](../results/forward_pinn/potential_comparison_radial_shallow.png)

#### 8.3.2 Radial Deep ($r_0 = 0.35$)

**Quá trình hội tụ loss:**

![Loss Convergence — Radial Deep](../results/forward_pinn/loss_convergence_radial_deep.png)

**So sánh điện thế PINN vs Analytical:**

![Potential Comparison — Radial Deep](../results/forward_pinn/potential_comparison_radial_deep.png)

#### 8.3.3 Tangential ($r_0 = 0.70$)

**Quá trình hội tụ loss:**

![Loss Convergence — Tangential](../results/forward_pinn/loss_convergence_tangential.png)

**So sánh điện thế PINN vs Analytical:**

![Potential Comparison — Tangential](../results/forward_pinn/potential_comparison_tangential.png)

#### 8.3.4 Oblique (off-axis)

**Quá trình hội tụ loss:**

![Loss Convergence — Oblique](../results/forward_pinn/loss_convergence_oblique.png)

**So sánh điện thế PINN vs Analytical:**

![Potential Comparison — Oblique](../results/forward_pinn/potential_comparison_oblique.png)

### 8.4 Phân tích kết quả

- **RE < 3%** cho tất cả cấu hình (mục tiêu: < 10%) ✅
- **Correlation > 0.9997** — mạng tái tạo gần như hoàn hảo dạng topo ✅
- **MAG ≈ 0.985–0.992** — biên độ chính xác đến 98.5–99.2% ✅
- **RDM < 0.023** — sai lệch topo rất nhỏ ✅
- Nguồn **tiếp tuyến** (tangential) cho RE thấp nhất (1.17%) — mô hình học tốt bipolar pattern
- Nguồn **sâu** (radial_deep, $r = 0.35$) có RE cao nhất (2.09%) — do tín hiệu yếu hơn ở bề mặt, khó tái tạo chính xác biên độ

### 8.4 Thời gian huấn luyện

- 5000 epochs × 4 cấu hình ≈ **8 phút** tổng cộng (trên GPU NVIDIA GeForce, Acer Aspire A715-43G)
- Mỗi cấu hình ≈ 2 phút

---

## 9. Cấu trúc mã nguồn

```
Thesis/
├── src/
│   ├── analytical/
│   │   └── spherical_forward.py    # Nghiệm giải tích (Zhang 1995)
│   ├── data/
│   │   └── generate_data.py        # Sinh dữ liệu mô phỏng
│   ├── models/
│   │   └── forward_pinn.py         # PINN cho bài toán thuận
│   ├── utils/
│   │   └── metrics.py              # Hàm đánh giá (RE, RDM, MAG, Corr)
│   └── experiments/
│       └── exp_forward.py          # Script thí nghiệm
├── tests/
│   └── test_analytical.py          # Test tính nhất quán vật lý
├── results/
│   ├── train_data.npz              # Dataset huấn luyện
│   ├── test_data.npz               # Dataset kiểm tra
│   └── forward_pinn/               # Kết quả (plots, metrics)
│       ├── loss_convergence_*.png
│       └── potential_comparison_*.png
├── docs/
│   └── phase2_forward_pinn.md      # Tài liệu này
└── pyproject.toml                  # uv project config
```

### 9.1 Dependency Stack

| Package | Version | Vai trò |
|---------|---------|---------|
| Python | 3.12 | Ngôn ngữ |
| PyTorch | 2.10.0+cu128 | Deep learning framework, auto-diff |
| NumPy | 2.4.3 | Tính toán số |
| SciPy | — | Hàm Legendre (`lpmv`) |
| Matplotlib | — | Vẽ biểu đồ |
| DeepXDE | 1.15.0 | PINN framework (để so sánh) |
| uv | — | Python package manager |

---

## 10. Tài liệu tham khảo

### Bài báo trực tiếp sử dụng

1. **Zhang, Z.** (1995). "A fast method to compute surface potentials generated by dipoles within multilayer anisotropic spheres." *Physics in Medicine and Biology*, 40(3), 335-349.
   - Cơ sở cho nghiệm giải tích, phương pháp ma trận truyền

2. **De Munck, J.C.** (1988). "The potential distribution in a layered anisotropic spheroidal volume conductor." *Journal of Applied Physics*, 64(2), 464-470.
   - Mở rộng cho vật dẫn dạng ellipsoid, bổ sung lý thuyết

3. **Raissi, M., Perdikaris, P., & Karniadakis, G.E.** (2019). "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations." *Journal of Computational Physics*, 378, 686-707.
   - Nền tảng lý thuyết PINN

### Kiến thức nền liên quan

4. **Sarvas, J.** (1987). "Basic mathematical and electromagnetic concepts of the biomagnetic inverse problem." *Physics in Medicine and Biology*, 32(1), 11.
   - Cơ sở toán học cho bài toán ngược sinh trắc

5. **Hallez, H., et al.** (2007). "Review on solving the forward problem in EEG source analysis." *Journal of NeuroEngineering and Rehabilitation*, 4, 46.
   - Tổng quan các phương pháp giải bài toán thuận EEG

6. **Mosher, J.C., Leahy, R.M., & Lewis, P.S.** (1999). "EEG and MEG: Forward solutions for inverse methods." *IEEE Transactions on Biomedical Engineering*, 46(3), 245-259.
   - Metrics RE, RDM, MAG, Correlation cho đánh giá

7. **Glorot, X. & Bengio, Y.** (2010). "Understanding the difficulty of training deep feedforward neural networks." *Proc. AISTATS*.
   - Xavier initialization

8. **Loshchilov, I. & Hutter, F.** (2017). "SGDR: Stochastic Gradient Descent with Warm Restarts." *ICLR*.
   - Cosine Annealing LR scheduler

---

## Phụ lục A: Tóm tắt luồng chạy (Pipeline)

```
┌───────────────────────────────────────────────────────────────┐
│  1. Khởi tạo SphericalHeadModel(radii, σ)                     │
│     → Tính transfer coefficients D_n (Zhang 1995)             │
│                                                               │
│  2. Đặt dipole (r₀, q) + electrodes (32 điểm trên r=1.0)      │
│     → model.forward() → φ_analytical (ground truth)           │
│                                                               │
│  3. Normalize: φ̃ = φ / max|φ|                                 │
│                                                               │
│  4. Khởi tạo ForwardPINNTrainer                               │
│     → 3 SubNets (Brain, Skull, Scalp)                         │
│     → Adam + CosineAnnealingLR                                │
│                                                               │
│  5. Training loop (5000 epochs):                              │
│     a. Lấy mẫu ngẫu nhiên interior + boundary points          │
│     b. Tính L_pde = Σ (∇²φ̂_k)²                                │
│     c. Tính L_pot = Σ (φ̂_in - φ̂_out)²                         │
│     d. Tính L_flux = Σ (σ_k ∂φ̂_k/∂r - σ_{k+1} ∂φ̂_{k+1}/∂r)²   │
│     e. Tính L_data = Σ (φ̂_scalp - φ̃_analytical)²              │
│     f. loss.backward() → clip grad → optimizer.step()         │
│                                                               │
│  6. Predict: φ̂ = SubNet_k(x,y,z) × φ_scale                    │
│                                                               │
│  7. Evaluate: RE, RDM, MAG, Correlation                       │
└───────────────────────────────────────────────────────────────┘
```

## Phụ lục B: Thuật ngữ Anh-Việt

| Tiếng Anh | Tiếng Việt |
|-----------|------------|
| Forward problem | Bài toán thuận |
| Inverse problem | Bài toán ngược |
| Source localization | Định vị nguồn |
| Current dipole | Lưỡng cực dòng (điện) |
| Dipole moment | Mô-men lưỡng cực |
| Conductivity | Độ dẫn điện |
| Boundary condition | Điều kiện biên |
| Transfer matrix | Ma trận truyền |
| Series expansion | Khai triển chuỗi |
| Legendre polynomial | Đa thức Legendre |
| Associated Legendre function | Hàm Legendre liên kết |
| Spherical harmonics | Hàm điều hòa cầu |
| Collocation points | Điểm colocation |
| Loss function | Hàm mất mát |
| Automatic differentiation | Đạo hàm tự động |
| Gradient clipping | Cắt gradient |
| Learning rate scheduler | Bộ lập lịch tốc độ học |
| Normalization | Chuẩn hóa |
| Multi-Layer Perceptron | Mạng đa lớp truyền thẳng |
| Ground truth | Giá trị đúng (chuẩn) |
| Epoch | Vòng lặp huấn luyện |
