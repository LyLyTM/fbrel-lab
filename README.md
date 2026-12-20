# fbrel-lab — Độ tin cậy phản hồi độ dài cố định của kênh rời rạc không nhớ

Mô phỏng chính xác bài báo **Yi Zong, "Fixed-Length Feedback Reliability of
Finite Discrete Memoryless Channels"** (arXiv:2612.28071, nộp 17/12/2026).

Bài báo xác định hàm độ tin cậy của mọi kênh rời rạc không nhớ hữu hạn với
độ dài khối cố định và phản hồi đầu ra nhân quả không nhiễu, khi số thông
điệp được ấn định chính xác là `M_n = ceil(exp(nR))`: số mũ lỗi tối ưu trung
bình và cực đại cùng hội tụ về một giới hạn. Với `r` là số hàng có support
rời nhau từng đôi tối đa, `kappa` là số đóng gói phân số
(`1/kappa = min_U max_y sum_{x∋y} U_x`), `R_s = log kappa`:

- `r = 1`: giá trị trò chơi bản ghi đã làm trơn `E^+(W,R)`;
- `r ≥ 2, R < R_s`: `+∞` (không lỗi); `R > R_s`: số mũ đóng gói cầu
  `E_sp(W,R)`;
- `2 ≤ r = kappa, R = R_s`: `+∞`; `2 ≤ r < kappa, R = R_s`: giá trị tới hạn
  `E_c(W)` qua dãy kiểm tra khả thi tuyến tính hữu tỉ.

Ví dụ kênh chu trình năm đỉnh (mỗi đỉnh có một đầu vào thường phát hai cạnh
kề với xác suất 1/2, và một bản sao phát hai cạnh đó với tổng xác suất 1/32,
còn lại phát ký hiệu `z`): tại cùng tốc độ giới hạn `log(5/2)`, ba số đếm
`A_n` (không lỗi tối đa), `ceil((5/2)^n)` và `n·ceil((5/2)^n)` cho số mũ
`+∞`, `log 32` và `log 4`.

## Cài đặt và chạy

Chỉ dùng thư viện chuẩn Python ≥ 3.10.

```bash
python3 -m unittest discover -s tests -v   # 27 test
python3 benchmarks/bench_fbrel.py          # 15 bảng benchmark (~80 giây)
```

## Nội dung

`fbrel_lab/core.py` cài đặt, với số học `Fraction` chính xác ở mọi đối tượng
hữu tỉ:

- support của hàng, `r`, và `kappa` bằng simplex LP hữu tỉ chính xác (kèm
  luật đầu ra đối ngẫu tối ưu `Q`, `min_x Q(S_x) = 1/kappa`);
- `T(a)` đóng gói nguyên (branch-and-bound trên nới lỏng LP) và đệ quy
  không lỗi `A_{j+1} = T(A_j)`, `A_j/kappa^j` giảm về `alpha`;
- `Z(rho)`, `G(rho)` của Gallager và số mũ đóng gói cầu `E_sp(R)` (tối ưu
  lồi trên đơn hình đầu vào, ổn định ở `rho` lớn nhờ miền log);
- lỗi trung bình tối ưu chính xác cho kênh nhỏ bằng DP trên vector trọng số
  thông điệp; liệt kê toàn bộ chiến lược (trung bình và cực đại) và tối ưu
  không phản hồi ở quy mô rất nhỏ;
- chiến lược phản hồi tường minh cho kênh chu trình năm đỉnh, đánh giá chính
  xác bằng DP nhóm `(khối lượng xác suất mỗi thông điệp, số lượng)`:
  bóc phần dư (khung không lỗi + đầu vào sao cho phần dư), phân bổ tỉ lệ,
  phân bổ hạn ngạch.

## Phát hiện chính (benchmark 15 bảng)

- **Bóc phần dư chạm gần cận dưới bài báo.** Chiến lược đơn giản — tại mỗi
  nút, `A_s` thông điệp khối lượng cao nhất dùng đầu vào thường theo mẫu
  không lỗi, phần dư dùng đầu vào sao — cho `P = 0` đúng tại `M = A_n`, và
  tại `M = ceil((5/2)^n)` cho `P ≈ (1/5)·32^-n`: đúng gấp 4 lần cận dưới
  `32^-n/20` của bài báo từ `n ≥ 8`, số mũ hữu hạn giảm 3,97 → 3,60
  (`n = 3..12`) tiến về `log 32 = 3,466` từ trên. Tổng quát hoá: với xác
  suất sao `c`, số mũ tiến về `log(1/c)` từ trên với mọi `c` kiểm tra
  (1/2 … 1/128).
- **Hằng số nhân khó hơn hẳn.** Cùng chiến lược bóc phần dư sụp đổ tại
  `2·ceil((5/2)^n)` và `n·ceil((5/2)^n)` (số mũ → 0,1 và 0,01 tại
  `n = 10`): phần dư sau bước nhảy `z` vẫn quá đông. Phân bổ tỉ lệ mọi
  nhóm (tối ưu tại tỉ lệ thường `f = 0,7`) đạt số mũ ~0,83 tại `2·ceil`,
  vẫn xa giới hạn tối ưu `log 4 = 1,386` — khoảng cách cấu trúc mà bài báo
  đóng bằng mã danh sách + vị trí cuối và kiểm tra LP tới hạn.
- **`B = E_sp(R_s) = log 4` chỉ đạt khi `rho → ∞`, hội tụ chậm.**
  `G(rho) − rho·R_s` tăng 0,25 → 1,35 khi `rho = 1 → 320`, khối lượng sao
  trong `U` tối ưu tiến về 0,4 = `2/5` (điểm cân bằng phân bổ của Mục 5.2:
  chi phí `p·log 32`, hệ số nhảy `5p/2`, cân bằng tại `p = 2/5` cho chi phí
  `log 4`).
- **Alpha và làm tròn.** `A_j/kappa^j` giảm về `alpha ≈ 0,76462` (C5),
  `0,81269` (C7), `0,88766` (C9), và đúng `4/5` cho Petersen
  (`A_j = 4·5^{j-1}`). Mất mát làm tròn `kappa·a − T(a)` chỉ là 0 hoặc 1/2
  (chu trình lẻ), 0 hoặc 1 (Petersen) — nhỏ xa so với cận `d` trong (5).
  Phần dư tại số đếm ấn định chiếm ~23,5% thông điệp nhưng chỉ gây lỗi
  `~32^-n/5`.
- **Phân loại hiếm khi ở nhánh tới hạn ngẫu nhiên.** Trong 300 kênh support
  ngẫu nhiên: 230 kênh có `kappa = r ≥ 2` (không lỗi bền tại `R_s`), chỉ 3
  kênh `2 ≤ r < kappa`, 13 kênh `r = 1` nhưng `kappa > 1` (dung lượng
  không lỗi bằng 0 dù `kappa > 1`, ví dụ đồ thị đầy đủ K5: `r=1`,
  `kappa=5/2`).
- **Phản hồi giúp ở quy mô nhỏ một cách chọn lọc.** Lỗi tối ưu chính xác:
  BSC không được lợi ở các ca kiểm tra (M≤5, n≤4), nhưng BEC và kênh Z
  được lợi rõ (Z(0,2), M=4, n=3: `43/500` so `59/500` không phản hồi;
  BEC(0,3), M=4, n=4: `351/8000` so `2637/40000`). `P_max^*` lớn hơn
  `P_av^*` khoảng 1,2–2 lần ở các ca liệt kê toàn bộ, dù hai số mũ giới hạn
  trùng nhau.
- **Cận danh sách Lemma 3.1 rất lỏng ở quy mô nhỏ** (cận 3–7 trong khi xác
  suất trượt mô phỏng 0,01–0,12), và `E_sp(R) = +∞` dưới `R_s` hiện rõ
  trong đường cong đóng gói cầu của kênh chu trình năm đỉnh, sụp về 0 tại
  dung lượng Shannon 1,214 (cao hơn `R_s = 0,916` nhờ đầu vào sao).

## English summary

Exact simulation of Zong's fixed-length feedback reliability function
(arXiv:2612.28071): rational LP for the fractional packing number `kappa`
and its dual, integer packing `T(a)` and zero-error counts `A_j` by
branch-and-bound, Gallager's `Z(rho)`/`G(rho)` and the sphere-packing
exponent (log-domain convex optimisation, stable at large `rho`), exact
optimal average/maximal errors for tiny channels by weight-vector DP and
full strategy enumeration, and explicit five-cycle feedback strategies
evaluated exactly by group DP. Headline findings: a simple excess-peeling
strategy (zero-error skeleton plus copy inputs for the excess) achieves
`P ≈ (1/5)·32^-n` at the prescribed count — exactly 4× the paper's lower
bound, exponent → `log 32` — but collapses at constant-multiple counts,
where the best proportional allocation reaches only ~0.83 of the optimal
`log 4`; `B = E_sp(R_s) = log 4` is approached only as `rho → ∞` with the
copy mass in the optimal input law tending to `2/5`; `alpha` is
0.76462 (C5), 0.81269 (C7), exactly 4/5 (Petersen); feedback helps BEC/Z
channels at small sizes but not BSC in the cases checked. Standard library
only; 27 unit tests and a 15-table benchmark.
