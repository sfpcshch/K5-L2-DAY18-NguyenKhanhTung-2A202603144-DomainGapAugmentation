# Báo cáo Day 18

Mã số: 2A202603144
Link fork GitHub: https://github.com/sfpcshch/K5-L2-DAY18-NguyenKhanhTung-2A202603144-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (Linux), GPU NVIDIA GeForce RTX 3050 Ti Laptop (CUDA device 0)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà soát bằng mắt toàn bộ 24 ảnh `test_real` (`results/test_labels.xml`) và 30 ảnh `real_train` (`results/train_labels.xml`) rồi đối chiếu lại qua `results/test_labels.jpg` và `results/train_labels.jpg`, kết quả từ lệnh `python scripts/lab.py labels` như sau:

- Tập `test_real` (24 ảnh): `109 car, 24 person` · so với nhãn gán sẵn: `giữ nguyên 115, chỉnh 8, thêm 10, xóa 20`.
- Tập `real_train` (30 ảnh): `144 car, 15 person` · so với nhãn gán sẵn: `giữ nguyên 141, chỉnh 4, thêm 14, xóa 32`.

Nhãn gán sẵn của YOLO26x mắc bốn nhóm lỗi chính: (1) gán nhầm phần phản chiếu nắp ca-pô của chính xe ghi hình ở đáy ảnh (`y = 268..300`) thành `car`, xuất hiện ở hàng loạt ảnh như `r019.jpg`, `r030.jpg`, `r045.jpg`, `r047.jpg`, `r050.jpg`, `r054.jpg`, `r058.jpg`; (2) gán nhầm người đang đi xe đạp thành `person` ở `r011.jpg`, `r012.jpg`, `r014.jpg`, `r018.jpg`, `r025.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg`, `r034.jpg`; (3) nhận nhầm biển báo xanh hoặc trụ hộp thư ven đường thành `car` (`r031.jpg`, `r030.jpg`) và tạo box trùng/lệch hoặc cắt cụt phần đầu đã che mờ của người đi bộ (`r024.jpg`, `r025.jpg`, `r026.jpg`, `r058.jpg`); (4) bỏ sót người đi bộ trong vùng tối/đông người (`r011.jpg`, `r015.jpg`, `r021.jpg`, `r058.jpg`, `r069.jpg`) và xe ở xa (`r016.jpg`, `r029.jpg`, `r030.jpg`, `r046.jpg`, `r060.jpg`).

Một trường hợp khó quyết định là box `person` ở vùng tối dưới tán cây bên làn xe đạp trong ảnh `r027.jpg` (gần nón cam bên phải, tọa độ `[364, 147, 377, 178]`): ở kích thước gốc 480×300 nhân vật rất tối và mảnh nên dễ nhầm là người đi bộ, nhưng khi phóng to và tăng sáng kiểm tra kỹ thì thấy tư thế hơi chúi về trước cùng bánh xe đạp bên dưới nên đã xóa theo đúng quy tắc bỏ người đang đi xe đạp. Một trường hợp ranh giới khác là xe ở sát mép phải ảnh `r024.jpg` (`[465, 143, 480, 169]`): thoạt nhìn dễ nhầm với biển báo trắng phía trên, nhưng khi phóng to thấy rõ kính chắn gió và gương chiếu hậu của ô tô nên đã giữ lại.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 67.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 45.0 | 60.0 | 29.9 | 81.8 |
| synth_only | 31.3 | 45.6 | 17.0 | 99.2 |

Mô hình `synth_only` đạt tới `99.2` AP50 trên `test_synth` nhưng tụt xuống chỉ còn `31.3` AP50 trên `test_real` (chênh lệch `67.9` điểm AP50, recall chỉ đạt `29.3%`), cho thấy domain gap rất lớn giữa dữ liệu CARLA và ảnh đường phố thật. Quan sát `results/synth_only_misses.jpg`, mô hình gần như bỏ sót toàn bộ các xe đỗ sát nhau hoặc bị che khuất một phần trong bãi đỗ/ngã tư như ở `r028.jpg` và `r020.jpg`, bỏ sót cả hai ô tô trắng kích thước lớn sát mép phải và 4 người đi bộ trong bóng râm vỉa hè ở `r015.jpg`, bỏ sót xe tải hộp Penske và hai người đi bộ ở `r011.jpg`, cũng như toàn bộ dãy xe đỗ bên trái và 3 người đi bộ ở `r032.jpg`.

Sự khác biệt rõ rệt nhất giữa ảnh thật (`real_train`) và ảnh mô phỏng (`synth`) nằm ở điều kiện ánh sáng và bố cục vật thể: 50% ảnh CARLA là ban đêm hoặc mưa, 25% có sương mù với mặt đường ướt phản chiếu bóng đèn giả lập và bề mặt 3D sạch, thường chỉ có 1–2 vật thể tách biệt ở giữa đường (kèm các xe buýt CARLA lớn không gán nhãn `car`), trong khi ảnh thật là cảnh ban ngày nhiều bóng râm cây cối, mật độ xe đỗ dày đặc chồng lấn nhiều lớp, có nắp ca-pô xe ghi hình ở đáy ảnh và có vùng làm mờ danh tính trên đầu người đi bộ.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Quá trình thử nghiệm được tiến hành theo từng biến kiểm soát trên cùng bộ nhãn đã chốt (`seed = 0`), kiểm tra trực quan `*_batch.jpg`, `*_misses.jpg` và `*_augmented.jpg` sau mỗi lượt:

1. **`exp1_mix200` (30 thật + 200 synth không lọc, `480`, `freeze=10`, `400` bước):** Giả thuyết rằng trộn thêm 200 ảnh CARLA sẽ bù thiếu hụt lớp `person` (`real_train` chỉ có 15 người). Kết quả AP50 thật tăng từ `45.0` lên `47.1` (`car` tăng `60.0 → 65.4`, `person` giảm nhẹ `29.9 → 28.8`), cho thấy thêm quá nhiều ảnh synth làm lệch phân phối về domain giả lập. Quyết định giảm lượng synth xuống 100 ở lượt kế tiếp.
2. **`exp2_mix100` (30 thật + 100 synth không lọc):** Giảm synth từ 200 xuống 100 giúp AP50 thật tăng vọt lên `50.2` (`car 65.0`, `person 35.5`, precision `78.9%`). Khi soi `results/exp2_mix100_batch.jpg`, tỉ lệ ảnh thật trong mỗi batch cân bằng hơn nên model học được lớp `person` từ synth mà không quên đặc trưng ảnh thật; tuy nhiên `results/exp2_mix100_misses.jpg` vẫn bỏ sót nhiều xe nhỏ ở `r028.jpg`, `r032.jpg` và người đi bộ vùng tối ở `r015.jpg`. Quyết định thử lọc ảnh synth theo thời tiết.
3. **`exp3_filter_day` (30 thật + 97 synth ban ngày trời quang + `synth_exclude.txt`):** Khi kiểm tra trực quan 112 ảnh ban ngày trời quang (`night=0, rain=0, fog=0`), phát hiện 15 ảnh lỗi (như `train-s-03-0054` gán nhãn `car` lên nắp ca-pô, `train-s-03-0034` và `0071` bỏ sót xe lớn sát lề, `train-s-03-0011`/`0026`/`0035` gán mảnh lốp nhỏ dưới xe buýt, `val-s-03-0007` xe buýt xuyên tường) nên đưa 15 ID này vào `experiments/synth_exclude.txt`, giữ lại 97 ảnh. Tuy nhiên kết quả tụt xuống `43.8` AP50 (`person` còn `23.8`). Soi `results/exp3_filter_day_batch.jpg` thấy nguyên nhân rõ ràng: 52/112 ảnh ban ngày trời quang chỉ có xe buýt CARLA khổng lồ chiếm nửa khung hình (`n_car=0`), làm mất cân bằng dữ liệu và thiếu cảnh người đi bộ trong vùng tối/bóng râm. Quyết định không dùng bộ lọc `night=0, rain=0, fog=0` mà giữ đa dạng thời tiết cho `person`, đồng thời chuẩn bị lọc theo `min_car=1` ở giai đoạn sau.
4. **`exp4_aug_simple` (dữ liệu `exp2_mix100` + chỉ augmentation đơn giản online):** Thêm `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `translate=0.1`, `scale=0.5`. `car` tăng lên `67.7` và recall tăng lên `57.1%`, nhưng `person` giảm xuống `28.5` (AP50 chung `48.1`). Soi `results/exp4_aug_simple_batch.jpg` thấy khi không có `mosaic`, `scale=0.5` tạo các khung ảnh xám thu nhỏ đơn lẻ và với `400` bước model chưa hội tụ hết biến đổi màu/tỉ lệ. Quyết định bật thêm `mosaic` và `mixup`.
5. **`exp5_aug_mosaic` (`exp4_aug_simple` + `mosaic=1.0`, `mixup=0.1`):** Giả thuyết ghép 4 ảnh (`mosaic`) sẽ đặt ảnh thật và ảnh CARLA cạnh nhau và tạo thêm cỡ vật thể nhỏ. Kết quả đạt `50.3` AP50 (`person` hồi phục lên `37.8`, `car 62.8`). Trong `results/exp5_aug_mosaic_batch.jpg`, các ô ghép giữa `r059.jpg` và ảnh CARLA vẫn giữ rõ hình dạng vật thể và box bám sát, nhưng `results/exp5_aug_mosaic_misses.jpg` vẫn còn cảnh nhận nhầm cột/thùng rác ở `r032.jpg` và sót xe nhỏ. Quyết định thử augmentation nâng cao offline.
6. **`exp6_offline_domain` (`exp5` + `offline`: `copies=1`, `apply_to=synth`, `style=fda`, `paste_car=2`, `paste_person=2`, `blur=0.5`, `noise=6`):** AP50 giảm xuống `47.5` (`car 63.7`, `person 31.3`). Soi `results/exp6_offline_domain_augmented.jpg` lộ ra hai lỗi trực quan rất rõ: (a) `fda` chuyển biên độ tần số thấp từ ảnh ngày nắng sang ảnh đêm/sương mù CARLA tạo các mảng quầng sáng loang màu cầu vồng trên mặt đường; (b) `paste_car` dán thêm ô tô đè trực tiếp lên thân xe buýt CARLA (vì xe buýt không có box nên hàm kiểm tra chồng lấn không tránh được). Quyết định bỏ `fda` trên ảnh đêm và không dán xe lên ảnh synth chứa xe buýt.
7. **`exp7_real_paste_640` (`real=4`, `synth=80` với `min_car=1` + `synth_exclude.txt`, `offline` dán lên `real` `copies=2` `paste_car=2`, `paste_person=3`, `brightness=0.2`, `contrast=0.2`, `blur=0.5`, `imgsz=640`, `iterations=1200`, `freeze=10`):** Kết hợp tăng độ phân giải `640` cho vật nhỏ, lọc bỏ hoàn toàn các ảnh synth chỉ có xe buýt bằng `min_car=1` (cùng `synth_exclude.txt`), cân bằng `real=4` (120 lượt ảnh thật) và dán vật thể lên nền thật. AP50 nhảy lên `55.2` (`car` vọt lên `73.2`, recall `63.2%`). Soi `results/exp7_real_paste_640_augmented.jpg` và `_batch.jpg`, vật thể dán lên nền đường thật khớp phối cảnh đường chân trời (`y=148`), nhưng xuất hiện người mặc áo cam nổi bật từ CARLA, kéo theo false positive lớp `person` tăng vọt (`23` FP, precision `person` chỉ `34.3%`).
8. **`exp8_unfreeze_640` (như `exp7`, mở đóng băng `freeze=0`, `iterations=1400`):** `car` tiếp tục tăng lên `75.2` (AP50 chung `56.8`, `person 38.3`), nhưng phân tích dự đoán chi tiết cho thấy `person` có tới `21` FP (precision `40.0%`), gồm nhận nhầm nón cam ở `r027.jpg` (do học nhầm người dán áo cam từ `paste_person`), nhận nhầm cột tối ở `r016.jpg`, và cắt đôi người đi bộ cao ở `r024.jpg` (chỉ dự đoán nửa thân trên khiến IoU < 0.5). Quyết định bỏ `paste_car`/`paste_person` và `mixup`, dùng ảnh `synth` gốc đã lọc (`min_car=1` + `synth_exclude.txt`) để lấy người đi bộ tự nhiên đa dạng chiều cao (`13–95` px).
9. **`exp9_clean_640` (`real=3`, `synth=150` với `min_car=1` + `synth_exclude.txt`, chỉ online `fliplr/hsv/translate/scale/mosaic`, `offline={}`, `imgsz=640`, `iterations=1200`, `freeze=10`):** Loại bỏ dán vật thể offline và `mixup` lập tức đẩy `person` AP50 từ `38.3` lên `44.9` (precision chung tăng `68.7% → 76.9%`), đưa AP50 thật lên `57.2` (`car 69.6`). Soi `results/exp9_clean_640_batch.jpg`, các mosaic sạch và sắc nét, box khớp chuẩn.
10. **`exp10_unfreeze_clean_640` (như `exp9_clean_640` nhưng `freeze=0`, `iterations=1400`):** AP50 thật giảm nhẹ còn `55.6` (`car 69.6`, `person 41.7`), chứng tỏ trên tập ảnh thật ít (`30` ảnh gốc), mở đóng băng toàn bộ backbone làm mất bớt biểu diễn tiền huấn luyện tốt cho lớp `person`. Quyết định giữ đóng băng sâu hơn ở mức `freeze=15` để bảo toàn thêm phần neck và tăng cân bằng `real=4`.
11. **`exp11_freeze15_640` (`real=4`, `synth=150` với `min_car=1` + `synth_exclude.txt`, online `fliplr/hsv/translate/scale/mosaic`, `imgsz=640`, `iterations=1200`, `freeze=15`):** Đạt kết quả cao nhất: **`62.8` AP50 thật** (`car 77.9`, `person 47.7`, recall `66.9%`, precision `76.7%`, `AP50 synth 99.8`). Trên `results/exp11_freeze15_640_batch.jpg`, cả ảnh thật và ảnh CARLA dưới tác động `mosaic`, `scale=0.5` và biến đổi màu HSV đều rõ ràng, không bị biến dạng phi thực tế. Trên `results/exp11_freeze15_640_misses.jpg`, hai người đi bộ lớn ở `r024.jpg` và phần lớn xe ở ngã tư `r020.jpg` đã được phát hiện đúng nên không còn nằm trong 6 ảnh sót nhiều nhất.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 45.0 | 60.0 | 29.9 | 54.1 | 70.6 | 81.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.3 | 45.6 | 17.0 | 29.3 | 81.2 | 99.2 |
| exp11_freeze15_640 | 120+150+0 | 1200 | 640 | 15 | 62.8 | 77.9 | 47.7 | 66.9 | 76.7 | 99.8 |
| exp9_clean_640 | 90+150+0 | 1200 | 640 | 10 | 57.2 | 69.6 | 44.9 | 62.4 | 76.9 | 99.8 |
| exp8_unfreeze_640 | 120+80+60 | 1400 | 640 | 0 | 56.8 | 75.2 | 38.3 | 67.7 | 68.7 | 99.6 |
| exp10_unfreeze_clean_640 | 90+150+0 | 1400 | 640 | 0 | 55.6 | 69.6 | 41.7 | 61.7 | 78.1 | 99.2 |
| exp7_real_paste_640 | 120+80+60 | 1200 | 640 | 10 | 55.2 | 73.2 | 37.3 | 63.2 | 70.0 | 99.8 |
| exp5_aug_mosaic | 30+100+0 | 400 | 480 | 10 | 50.3 | 62.8 | 37.8 | 51.9 | 76.7 | 99.9 |
| exp2_mix100 | 30+100+0 | 400 | 480 | 10 | 50.2 | 65.0 | 35.5 | 56.4 | 78.9 | 100.0 |
| exp4_aug_simple | 30+100+0 | 400 | 480 | 10 | 48.1 | 67.7 | 28.5 | 57.1 | 71.0 | 100.0 |
| exp6_offline_domain | 30+100+100 | 400 | 480 | 10 | 47.5 | 63.7 | 31.3 | 51.1 | 76.4 | 99.8 |
| exp1_mix200 | 30+200+0 | 400 | 480 | 10 | 47.1 | 65.4 | 28.8 | 54.1 | 71.3 | 99.8 |
| exp3_filter_day | 30+97+0 | 400 | 480 | 10 | 43.8 | 63.8 | 23.8 | 52.6 | 73.7 | 99.9 |

Cấu hình được chọn là **`exp11_freeze15_640`**, đạt **62.8 điểm AP50** trên 24 ảnh thật, tăng **+17.8 điểm AP50** so với baseline `real_only` (`45.0 → 62.8`), cải thiện đồng đều cả hai lớp: `car` tăng **+17.9 điểm** (`60.0 → 77.9`) và `person` tăng **+17.8 điểm** (`29.9 → 47.7`), trong khi precision tăng từ `70.6%` lên `76.7%` và recall tăng từ `54.1%` lên `66.9%`.

Giới hạn quan trọng của kết quả này là toàn bộ 11 thử nghiệm đều được so sánh, chẩn đoán lỗi và lựa chọn trên **cùng một tập 24 ảnh `test_real`** (chỉ có 109 box `car` và 24 box `person`) với duy nhất một `seed = 0`. Với kích thước mẫu đánh giá nhỏ như vậy (đặc biệt chỉ 24 `person`, nên mỗi 1 TP/FP làm AP50 biến động vài điểm), việc lặp đi lặp lại quá trình chọn siêu tham số dựa trên điểm số của 24 ảnh này dễ tạo ra sai lệch chọn lọc thích nghi (adaptive overfitting vào đặc trưng riêng của 24 khung hình công khai) và nhiễu ngẫu nhiên theo seed; do đó mức cải thiện thực chất cần được kiểm chứng độc lập trên tập chấm ẩn của Coach.
