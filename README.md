# AI2010, buổi 7: Từ hệ chuyên gia đến học máy và học sâu

Bài tập của [slide buổi 7](https://courses.educhanel.space/introduction-ai/2627-1/lecture-07-he-chuyen-gia-hoc-may-va-hoc-sau.html#/lec07-s09), học phần Giới thiệu Trí tuệ nhân tạo, học kỳ 1 năm học 2026–2027.

**Họ và tên:** Ngô Đức Quyền  
**MSSV:** 26022998

| File | Nội dung |
|---|---|
| `iris_classification.py` | Chương trình mẫu của học phần, giữ nguyên |
| `compare_models.py` | Phần mở rộng: luật viết tay, hồi quy logistic, mạng nơ-ron |
| `confusion_matrices.png` | Ma trận nhầm lẫn của ba cách |

## 1. Cách chạy

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python iris_classification.py
.venv\Scripts\python compare_models.py
```

## 2. Demo phân loại hoa Iris

Bộ Iris có 150 mẫu, 3 loài, mỗi mẫu có 4 số đo (dài và rộng của đài hoa và cánh hoa). Kết quả của chương trình mẫu:

```
Train / test: 112 38
Accuracy: 0.9210526315789473
Confusion matrix (rows=true, columns=predicted):
[[12  0  0]
 [ 0 12  1]
 [ 0  2 11]]
Classes: ['setosa' 'versicolor' 'virginica']
```

Vai trò của từng bước:

1. **Nạp dữ liệu** (`load_iris`): lấy bộ dữ liệu có sẵn trong Scikit-learn.
2. **Chia train/test** 75/25 có phân tầng (`stratify`): giữ tỷ lệ ba loài gần như nhau ở hai tập. Tập test không tham gia huấn luyện.
3. **Chuẩn hóa** (`StandardScaler`): đưa các đặc trưng về cùng thang đo. Bộ chuẩn hóa nằm trong pipeline nên chỉ học từ tập train, tránh rò rỉ thông tin từ tập test.
4. **Huấn luyện** hồi quy logistic.
5. **Đánh giá**: mô hình đúng 35/38 mẫu (92,1%). Setosa được nhận đúng hết, 3 lỗi đều là nhầm giữa versicolor và virginica.

## 3. Mở rộng: so sánh ba cách tiếp cận

Hệ luật viết tay (mô phỏng cách làm của hệ chuyên gia):

```
NẾU dài cánh hoa < 2,5 cm            → setosa
NGƯỢC LẠI NẾU rộng cánh hoa < 1,75 cm → versicolor
CÒN LẠI                              → virginica
```

| Cách làm | Một lần chia (38 mẫu test) | 5-fold lặp 10 lần (trung bình ± độ lệch chuẩn) |
|---|---|---|
| Luật viết tay | 94,7% (36/38) | 96,0% ± 2,9% |
| Hồi quy logistic | 92,1% (35/38) | 95,3% ± 3,5% |
| Mạng nơ-ron 4-8-3 | 94,7% (36/38) | 95,5% ± 3,6% |

![Ma trận nhầm lẫn](confusion_matrices.png)

Nhận xét:

- Ba cách gần như ngang nhau. Chênh lệch ở một lần chia chỉ là 1 mẫu, nhỏ hơn nhiều so với dao động giữa các lần chia, nên không kết luận được cách nào tốt hơn.
- Luật viết tay không hẳn được so sánh công bằng: hai ngưỡng 2,5 và 1,75 là kiến thức đã biết về chính bộ Iris này, tức là đã "nhìn" cả dữ liệu test. Con số của nó có thể lạc quan hơn thực tế.
- Với bài toán nhỏ, ít đặc trưng, mô hình phức tạp hơn không mang lại lợi ích rõ rệt.

## 4. Phân biệt hệ chuyên gia, học máy và học sâu

| Tiêu chí | Hệ chuyên gia | Học máy | Học sâu |
|---|---|---|---|
| Tri thức đến từ đâu | Con người viết thành luật | Học từ dữ liệu | Học từ dữ liệu |
| Đặc trưng | Con người chọn | Thường do con người thiết kế | Mô hình tự học qua nhiều lớp |
| Lượng dữ liệu cần | Không cần để huấn luyện (vẫn cần để kiểm tra) | Vừa phải | Thường rất lớn |
| Khả năng giải thích | Cao, chỉ ra được luật đã dùng | Tùy mô hình | Thường thấp |
| Khi tri thức thay đổi | Sửa luật bằng tay | Huấn luyện lại | Huấn luyện lại hoặc tinh chỉnh |

Học sâu là một nhánh của học máy. Hệ chuyên gia và học máy đều thuộc AI.

Ba cách học máy: **có giám sát** (dữ liệu kèm nhãn, như bài Iris này), **không giám sát** (tự tìm cấu trúc, như phân cụm) và **tăng cường** (học qua tương tác và phần thưởng).

## 5. Kiến trúc cơ bản của mạng nơ-ron nhân tạo

**Một nơ-ron** nhân mỗi đầu vào với một trọng số, cộng lại cùng hệ số chệch (bias), rồi đưa qua hàm kích hoạt:

$$y = f(w_1x_1 + w_2x_2 + \dots + w_nx_n + b)$$

**Mạng nơ-ron** xếp các nơ-ron thành lớp. Mạng dùng trong `compare_models.py`:

```mermaid
flowchart LR
    I["Lớp vào<br/>4 số đo"] --> H["Lớp ẩn<br/>8 nơ-ron, ReLU"] --> O["Lớp ra<br/>3 nơ-ron, softmax"]
```

- **Lớp vào** nhận 4 đặc trưng đã chuẩn hóa.
- **Lớp ẩn** biến đổi chúng thành 8 giá trị trung gian. ReLU, f(z) = max(0, z), tạo tính phi tuyến. Không có hàm phi tuyến thì xếp nhiều lớp cũng chỉ tương đương một phép biến đổi tuyến tính.
- **Lớp ra** cho 3 xác suất có tổng bằng 1, chọn loài có xác suất cao nhất.
- Số tham số: (4×8 + 8) + (8×3 + 3) = **67**.

**Huấn luyện** gồm: lan truyền xuôi để dự đoán, tính hàm mất mát, lan truyền ngược để tính gradient, rồi cập nhật trọng số, lặp lại nhiều lần.

Mạng này chỉ có một lớp ẩn nên là mạng nông. Học sâu dùng nhiều lớp ẩn.

## 6. Câu hỏi thảo luận

### Khi nào nên dùng hệ chuyên gia thay vì học máy?

Nên dùng hệ chuyên gia khi:

- Quy tắc đã rõ, ổn định, nằm trong phạm vi hẹp, ví dụ kiểm tra điều kiện xét học bổng theo quy chế.
- Không có hoặc có rất ít dữ liệu gán nhãn.
- Cần giải thích được từng quyết định, hoặc hậu quả sai nghiêm trọng nên phải kiểm soát từng luật.
- Chi phí sửa vài luật thấp hơn chi phí thu thập dữ liệu và huấn luyện lại.

Nên chuyển sang học máy khi luật quá nhiều hoặc khó viết thành lời (nhận dạng ảnh, giọng nói), khi các luật bắt đầu mâu thuẫn, hoặc khi quy luật thay đổi thường xuyên và có dữ liệu mới. Hai cách cũng có thể kết hợp: mô hình học máy dự đoán, luật chặn các trường hợp không hợp lệ.

### Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán?

- **Nhiều tham số.** Mạng ví dụ ở trên có 67 tham số, còn mạng học sâu có thể có hàng triệu đến hàng tỷ. Ít dữ liệu thì mạng dễ học thuộc (overfitting) thay vì học quy luật chung.
- **Tự học đặc trưng.** Với ảnh hay âm thanh, đầu vào là điểm ảnh hoặc tín hiệu thô. Mạng phải tự tìm ra đặc trưng, nên cần thấy nhiều ví dụ đa dạng.
- **Huấn luyện lặp nhiều lần.** Mỗi vòng phải lan truyền xuôi và ngược qua mọi lớp trên toàn bộ dữ liệu. Khối lượng này chủ yếu là phép nhân ma trận, nên GPU và TPU, vốn tính song song tốt, được dùng nhiều.

Không phải lúc nào cũng phải huấn luyện từ đầu: học chuyển giao (transfer learning) tinh chỉnh một mô hình đã huấn luyện sẵn, cần ít dữ liệu và tính toán hơn.

## 7. Giới hạn

- Iris rất nhỏ và sạch, kết quả ở đây không đại diện cho dữ liệu thực tế.
- Độ chính xác của một lần chia phụ thuộc vào việc mẫu nào rơi vào tập test.
- Chưa tinh chỉnh siêu tham số cho hai mô hình học máy.
