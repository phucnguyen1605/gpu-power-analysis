# Quy trình hoàn chỉnh làm Bài tập lớn Xác suất Thống kê

Tài liệu tổng hợp từ góp ý chung của giảng viên về việc chỉnh sửa BTL, áp vào đề tài
**phân tích các yếu tố ảnh hưởng đến công suất thiết kế tối đa (`Max_Power`) của GPU rời**.
Dùng làm khung để rà lại từng mục của bản báo cáo cũ.

- Bản cũ để đối chiếu: nhánh `feat/consolidated-report`, thư mục
  `Mau_bao_cao_Xac_suat_thong_ke/` (các đường dẫn `sections/...` trong tài liệu này tính
  từ thư mục đó).
- Bản chỉnh sửa sẽ được dựng dần trong thư mục `final/` này.

---

## 0. Nguyên tắc chung (đọc trước khi sửa bất kỳ mục nào)

1. **Một bài toán, một mục tiêu.** Cả báo cáo trả lời đúng một câu hỏi:
   *những thông số kỹ thuật nào ảnh hưởng đến `Max_Power`, theo chiều nào và mạnh bao nhiêu?*
   Mọi phân tích phải phục vụ câu hỏi này. Phần nào không phục vụ thì bỏ hoặc chuyển thành
   phần phụ.
2. **Mạch liên tục.** Mỗi mục mở đầu bằng lý do nó tồn tại (nối từ mục trước) và kết thúc
   bằng hệ quả cho mục sau. Không có mục "đứng riêng".
3. **Không chép sách.** Không trình bày lại định nghĩa, công thức, định lý. Chỉ nói: dùng
   phương pháp gì, trên biến nào, vì sao, cần giả định gì.
4. **Kiểm tra giả định trước khi áp dụng.** ANOVA, hồi quy... chỉ dùng được khi điều kiện
   được kiểm tra (chuẩn, phương sai đều, độc lập, không đa cộng tuyến). Nếu vi phạm thì nói
   rõ cách xử lý.
5. **Không có đúng sai tuyệt đối.** Thống kê là chọn góc nhìn và kỹ thuật phù hợp. Điều
   quan trọng là lập luận được vì sao chọn cách đó và thừa nhận hạn chế.
6. **Nhận xét có "tính người".** Không đọc lại con số mà bảng/hình đã hiển thị. Phải giải
   thích, đánh giá và đưa ra bước tiếp theo.
7. **Kết luận là câu trả lời, không phải bản tóm tắt.** Kết luận chốt lại câu hỏi ở mục 0,
   không liệt kê lại kết quả từng mục.
8. **Liên hệ, không phải nhân quả.** Dữ liệu là quan sát (không phải thí nghiệm), nên chỉ
   kết luận được biến nào *gắn với* / *giải thích được* `Max_Power`. Chữ "ảnh hưởng" trong
   đề bài hiểu theo nghĩa thống kê này, và phải nêu rõ ở phần hạn chế.
9. **Chuyên môn đề xuất, kiểm định củng cố, mô hình bội kết luận.** Danh sách biến ứng
   viên lấy từ hiểu biết về phần cứng; kiểm định ở bước sàng lọc là bằng chứng hỗ trợ, không
   phải bộ lọc máy móc "p < α thì giữ". Kết luận cuối cùng về từng biến dựa trên mô hình bội.

---

## 1. Sơ đồ quy trình (theo bảng của thầy)

```
Đặt bài toán (đầu ra = Max_Power)
        │
        ▼
┌──────────────────────┐   ┌──────────────────────┐   ┌──────────────────────┐
│ Mô tả & làm sạch     │──▶│ Sàng lọc biến        │──▶│ Xây dựng mô hình     │
│ dữ liệu              │   │ giải thích           │   │ hồi quy              │
└──────────────────────┘   └──────────────────────┘   └──────────┬───────────┘
                                                                 │
                                                                 ▼
                                                     ┌──────────────────────┐
                                                     │ Kiểm tra mô hình     │
                                                     │ • Điều kiện tồn tại  │
                                                     │ • Độ phù hợp         │
                                                     └──────────┬───────────┘
                                                                ▼
                                                            Kết luận
```

Mô hình hồi quy biểu diễn mối quan hệ giữa **đầu ra** và **các biến giải thích**. Các
kiểm định (1 mẫu, 2 mẫu, ANOVA, tương quan) nằm ở bước **sàng lọc biến**, không phải các
bài toán độc lập.

Sơ đồ đọc một chiều, nhưng thực tế là **vòng lặp**: nếu bước kiểm tra phát hiện vi phạm
(phần dư lệch, phương sai không đều, điểm ảnh hưởng lớn) thì quay lại sửa mô hình (biến
đổi biến, thêm/bỏ biến, dùng SE vững). Báo cáo phải ghi lại đã quay lại những gì và vì sao.

---

## 2. Các bước chi tiết

### Bước 0. Đặt bài toán (Mục 1: Tổng quan dữ liệu)

**Cần trả lời**
- Đầu ra là gì, đo bằng gì, vì sao chọn nó làm biến phụ thuộc?
- Câu hỏi chính duy nhất là gì? Các câu hỏi con nào phục vụ nó?
- Dữ liệu đến từ đâu, phạm vi (thời gian, loại GPU) ra sao?

**Áp vào đề GPU**
- Đầu ra: `Max_Power` (W). Lý do chọn: quyết định thiết kế tản nhiệt, bộ nguồn, chi phí
  vận hành; là thông số người dùng và nhà sản xuất đều quan tâm.
- Câu hỏi chính: thông số kỹ thuật nào giải thích công suất tối đa của GPU rời.
- Câu hỏi con: phân khúc (laptop/desktop) có ảnh hưởng không? hãng có ảnh hưởng không?
  ảnh hưởng của hãng có phụ thuộc phân khúc không? các thông số số (băng thông, tiến trình,
  bộ nhớ) liên hệ với công suất thế nào?

**Checklist**
- [ ] Chỉ có **một** mục tiêu chính, các mục tiêu con đánh số và phục vụ nó.
- [ ] Có lý do chọn biến phụ thuộc.
- [ ] Không còn nhắc đến biến đã loại khỏi mô hình (ví dụ: xung nhịp lõi) như một biến giải thích.

---

### Bước 1. Kế hoạch phương pháp (Mục 2: thay cho "Cơ sở lý thuyết")

**Cần trả lời**: từ bộ dữ liệu này, nhóm dùng **phương pháp nào**, **cho biến nào**,
**vì sao**. Không viết lại công thức trong giáo trình.

**Mẫu bảng nên có**

| Câu hỏi con | Biến liên quan | Phương pháp | Vì sao chọn | Giả định cần kiểm tra | Nếu vi phạm thì |
|---|---|---|---|---|---|
| Hình dạng phân phối của đầu ra | `Max_Power` | Thống kê mô tả, histogram, boxplot | Quyết định có cần biến đổi log | — | — |
| Phân khúc có ảnh hưởng? | `Max_Power` × Laptop/Desktop | Kiểm định 2 mẫu (Welch t) | 2 nhóm độc lập, phương sai có thể khác | Chuẩn (hoặc n lớn), độc lập | Mann–Whitney đối chiếu |
| Hãng có ảnh hưởng? | `Max_Power` × hãng | ANOVA 1 yếu tố + Tukey | So sánh > 2 nhóm | Chuẩn phần dư, phương sai đều (Levene) | Welch ANOVA / Kruskal–Wallis đối chiếu |
| Hãng × phân khúc có tương tác? | `Max_Power` × hãng × phân khúc | ANOVA 2 yếu tố | Quyết định có cần số hạng tương tác | Như trên, thiết kế không cân bằng → SS loại III | Báo cáo hạn chế |
| Biến số nào liên hệ với đầu ra? | băng thông, tiến trình, bộ nhớ | Tương quan, biểu đồ phân tán | Chọn biến và dạng biến đổi | Tuyến tính | Biến đổi log |
| Mô hình cuối | tất cả biến qua sàng lọc | Hồi quy tuyến tính bội (log) | Lượng hóa đồng thời các yếu tố | Tuyến tính, chuẩn phần dư, phương sai đều, độc lập, VIF | SE vững theo cụm, HC3 |

**Checklist**
- [ ] Không còn đoạn chép định nghĩa/công thức từ sách (hoặc chỉ giữ ở mức một dòng ký hiệu
      cần dùng cho mô hình).
- [ ] Mỗi phương pháp gắn với một câu hỏi con và một biến cụ thể.
- [ ] Mức ý nghĩa α được chọn và **có lý do**: n ≈ 2000 làm khác biệt rất nhỏ cũng "có ý
      nghĩa", và báo cáo thực hiện nhiều phép kiểm định nên cần ngưỡng chặt hơn 0,05
      (α = 0,005). Luôn kèm độ lớn hiệu ứng, không chỉ p-value.
- [ ] Ghi rõ cách đánh giá tính chuẩn: **QQ-plot là căn cứ chính**; Shapiro–Wilk với n lớn
      gần như luôn bác bỏ nên chỉ tham khảo; với n lớn có thể dựa vào định lý giới hạn trung tâm.
- [ ] Không có lý thuyết "mồ côi" (trình bày nhưng không dùng ở đâu).

---

### Bước 2. Mô tả và làm sạch dữ liệu (Mục 3: Tiền xử lý)

**Cần trả lời** cho từng quyết định: **làm gì → vì sao → ảnh hưởng gì đến phân tích sau**.

> **Lưu ý của thầy:** không cần ghi chi tiết cách xử lý tiền xử lý (regex, tên hàm, từng thao tác
> chuỗi). Thân bài chỉ nêu **quyết định và lý do**, kèm bảng số dòng; chi tiết kỹ thuật đưa ra
> phụ lục. Mục 3 nên ngắn (khoảng 2–3 trang).

- Lọc phạm vi: chỉ giữ GPU rời. Vì sao?
- Chọn biến: biến nào giữ, biến nào bỏ, vì sao (khuyết nhiều, trùng thông tin, không liên quan).
- Dữ liệu khuyết: tỉ lệ bao nhiêu, xử lý thế nào (bỏ dòng, không điền), vì sao.
- Ngoại lai: phát hiện bằng cách nào; **giữ hay bỏ, vì sao**. Phân biệt giá trị cực trị
  thật (card cao cấp) với lỗi nhập liệu (ví dụ 1 W của HD 6850).
- Chuẩn hóa đơn vị: bỏ chữ "Watts", "MHz", xử lý ký hiệu "(x N)".

**Áp vào đề GPU**: `Core_Speed` khuyết nhiều → loại khỏi tập phân tích chính, và phải nói
rõ hệ quả: mô hình không đánh giá được ảnh hưởng của xung nhịp, và có thể gây **sai lệch do
bỏ sót biến** (một phần ảnh hưởng của xung nhịp "dồn" vào các biến còn lại).

Khi bỏ các dòng khuyết (complete-case), phải nêu **giả định ngầm**: dữ liệu khuyết xảy ra
ngẫu nhiên, không liên quan hệ thống đến `Max_Power`. Nếu có dấu hiệu ngược lại (ví dụ dòng
khuyết tập trung ở GPU đời cũ hoặc một hãng) thì ghi thành hạn chế.

**Checklist**
- [ ] Mỗi quyết định có câu "giữ/bỏ vì...".
- [ ] Có bảng số dòng trước/sau từng bước lọc.
- [ ] Mọi phân tích sau dùng **đúng** bộ dữ liệu này, không làm sạch thêm ở các mục sau.

---

### Bước 3. Thống kê mô tả (Mục 4.1)

**Mục đích**: hiểu đầu ra và các biến giải thích **để chuẩn bị cho mô hình**, không phải
liệt kê số liệu.

**Cần làm**
- Phân phối của `Max_Power`: lệch phải? → lý do dùng `ln(Max_Power)`.
- Đầu ra theo từng biến phân loại (boxplot theo hãng, theo phân khúc) → gợi ý cho bước sàng lọc.
- Ma trận tương quan / biểu đồ phân tán giữa đầu ra và biến số → gợi ý dạng biến đổi,
  cảnh báo đa cộng tuyến.

**Checklist**
- [ ] Mỗi hình/bảng có nhận xét đủ 4 ý (xem mục 3 của tài liệu này).
- [ ] Kết mục bằng đoạn "những điều cần kiểm định ở bước sàng lọc".
- [ ] Hình đọc được, số dùng dấu phẩy thập phân thống nhất.

---

### Bước 4. Sàng lọc biến giải thích (Mục 4.2 – 4.5)

**Mục đích**: với mỗi biến ứng viên, trả lời *"có nên đưa vào mô hình không?"*.

**Cách lập luận đúng** (nguyên tắc 9):
1. **Danh sách ứng viên lập trước** từ hiểu biết phần cứng: băng thông, tiến trình, bộ nhớ,
   hãng, phân khúc; mỗi biến có một câu lý do vì sao *có thể* liên quan đến công suất.
2. **Kiểm định đơn biến củng cố hoặc đặt nghi vấn** cho từng ứng viên.
3. **Không loại biến chỉ vì p-value đơn biến lớn**, và không giữ biến chỉ vì p-value nhỏ:
   - Khác biệt khi xét riêng có thể do **biến gây nhiễu** (ví dụ: các hãng khác nhau về công
     suất một phần vì dùng tiến trình khác nhau).
   - Biến không có ý nghĩa khi xét riêng vẫn có thể quan trọng khi có các biến khác.
   Vì vậy câu kết của mỗi tiểu mục nên là "⇒ giữ X trong mô hình bội để kiểm tra khi đã kiểm
   soát các biến khác", và Mục 4.6 mới là nơi kết luận.
4. Nêu hạn chế: sàng lọc và ước lượng dùng **cùng một bộ dữ liệu** nên p-value của mô hình
   cuối có phần lạc quan; kiểm định chéo theo kiến trúc giúp bù một phần.

Mỗi tiểu mục viết theo khung:
1. **Câu hỏi sàng lọc** (nối từ thống kê mô tả).
2. **Vì sao chọn phương pháp này** cho biến này.
3. **Kiểm tra giả định** (chuẩn, phương sai đều, độc lập) và cách xử lý nếu vi phạm.
4. **Kết quả** (giả thuyết, thống kê kiểm định, p-value, kết luận thống kê).
5. **Ý nghĩa thực tế** (độ lớn khác biệt, giải thích bằng kiến thức phần cứng).
6. **Quyết định cho mô hình**: ⇒ biến X **được/không được** đưa vào mô hình hồi quy.

**Áp vào đề GPU**

| Tiểu mục | Câu hỏi sàng lọc | Quyết định dẫn tới |
|---|---|---|
| Kiểm định 1 mẫu | Mức công suất nền của GPU rời có vượt một ngưỡng tham chiếu không? | Chỉ giữ nếu ngưỡng **có lý do chuyên môn** (ví dụ 75 W là mức khe PCIe cấp, phải dẫn nguồn); nếu không lập luận được thì chuyển thành một phần của thống kê mô tả |
| Kiểm định 2 mẫu | Laptop và desktop có khác nhau về công suất không? | Đưa biến giả Laptop vào mô hình |
| ANOVA 1 yếu tố | Các hãng có khác nhau về công suất không? | Giữ hay bỏ biến hãng |
| ANOVA 2 yếu tố | Ảnh hưởng của hãng có phụ thuộc phân khúc không? | Có/không thêm số hạng tương tác |
| Tương quan biến số | Biến số nào liên hệ tuyến tính với `ln(Max_Power)`? | Chọn ln B, L, ln M; cảnh báo VIF |

**Checklist**
- [ ] Mỗi tiểu mục kết bằng một câu quyết định cho mô hình.
- [ ] Có kiểm tra giả định **trước** khi kết luận.
- [ ] Không có kiểm định nào "không dẫn đi đâu".

---

### Bước 5. Xây dựng mô hình (Mục 4.6, phần đầu)

**Cần trả lời**
- Vì sao chọn biến phụ thuộc là `ln(Max_Power)` (từ bước 3).
- Mô hình gồm biến nào, **mỗi biến lấy lý do từ bước 4**.
- Vì sao biến đổi log các biến số (quan hệ nhân, phân phối lệch).
- Cách ước lượng (OLS) và vì sao dùng SE vững theo cụm kiến trúc (các card cùng kiến trúc
  không độc lập).

**Checklist**
- [ ] Phương trình mô hình viết rõ, ký hiệu khớp với Mục 2.
- [ ] Không còn biến đã bị loại ở Mục 3.

---

### Bước 6. Kiểm tra mô hình (Mục 4.6, phần sau)

Tách rõ hai phần như sơ đồ của thầy:

**6a. Điều kiện tồn tại mô hình (giả định)**

| Giả định | Cách kiểm tra | Nếu vi phạm |
|---|---|---|
| Tuyến tính | Phần dư vs giá trị dự báo | Biến đổi biến |
| Phân phối chuẩn của phần dư | **QQ-plot** (chính); Shapiro / Jarque–Bera chỉ tham khảo vì n lớn | n lớn → dựa vào định lý giới hạn trung tâm, nêu hạn chế |
| Phương sai đều | Breusch–Pagan, White | SE vững (HC3 / cụm) |
| Độc lập | Cấu trúc cụm theo kiến trúc | SE cụm (CR1) |
| Không đa cộng tuyến | VIF | Bỏ/gộp biến |
| Không có điểm ảnh hưởng quá lớn | Leverage, Cook's distance; chạy lại mô hình khi bỏ các điểm này để so sánh | Chỉ bỏ nếu là **lỗi dữ liệu** (đã xử lý ở Mục 3); nếu là giá trị thật thì giữ và báo cáo độ nhạy |

**6b. Độ phù hợp của mô hình**
- R², R² hiệu chỉnh: mô hình giải thích được bao nhiêu biến thiên.
- Kiểm định F (Wald) tổng thể.
- Kiểm định ý nghĩa từng hệ số.
- Kiểm định chéo (5-fold theo kiến trúc): RMSE, MAE, R² ngoài mẫu.
- Dự báo minh họa vài GPU cụ thể và so với giá trị thật.

**Diễn giải hệ số** (ví dụ theo lần chạy gần nhất; số trong báo cáo luôn lấy từ macro do
code sinh ra, không chép tay từ đây):
- Tăng băng thông 1% → công suất tăng khoảng 0,68% (khi giữ các biến khác cố định).
- Tiến trình lớn hơn 1 nm → công suất tăng khoảng 1,3%.
- Bộ nhớ: p ≈ 0,043, **không** có ý nghĩa ở α = 0,005.
- ATI có ý nghĩa; AMD không khác Nvidia.
- Laptop thấp hơn desktop khoảng 39% (e^(−0,494) − 1).

**Checklist**
- [ ] Có đủ cả 6a và 6b, tách tiêu đề rõ ràng.
- [ ] Mỗi kết quả kiểm tra có câu "vậy mô hình có dùng được không, cần lưu ý gì".
- [ ] Lời văn khớp với số liệu macro mới nhất.

---

### Bước 7. Kết luận (Mục 5)

**Cần trả lời đúng câu hỏi ở bước 0**, không liệt kê lại kết quả từng mục.

Khung gợi ý:
1. **Câu trả lời chính**: yếu tố nào gắn với / giải thích được `Max_Power`, chiều và độ lớn.
2. **Mức tin cậy**: mô hình giải thích được bao nhiêu, kiểm tra giả định ra sao.
3. **Ý nghĩa thực tế**: điều này nói gì với người thiết kế, chọn bộ nguồn, tản nhiệt.
4. **Hạn chế**: dữ liệu quan sát (chỉ kết luận liên hệ, không nhân quả); dữ liệu đến 2017;
   thiếu xung nhịp (sai lệch do bỏ sót biến); giả định dữ liệu khuyết ngẫu nhiên; sàng lọc
   và ước lượng trên cùng dữ liệu; cụm kiến trúc; mất cân bằng hãng...
5. **Hướng tiếp theo**: thu thập thêm dữ liệu mới (2018–2025), thêm biến, kiểm chứng ngoài mẫu.

**Checklist**
- [ ] Mở đầu bằng câu trả lời cho câu hỏi chính.
- [ ] Không có kết luận mâu thuẫn với Mục 4.6.
- [ ] Có hạn chế và hướng phát triển.

---

## 3. Mẫu viết nhận xét cho mỗi bảng/hình

Mỗi nhận xét cần đủ 4 ý:

1. **Thấy gì**: một câu, chỉ điểm nổi bật (không đọc lại toàn bộ số).
2. **Vì sao**: giải thích bằng kiến thức chuyên ngành.
3. **Hệ quả**: điều này ảnh hưởng gì đến mô hình/phân tích.
4. **Bước tiếp theo**: nối sang phần sau.

> **Không nên**: "Giá trị lớn nhất là 500 W, nhỏ nhất là 10 W, trung bình là 120 W."
>
> **Nên**: "Phân phối `Max_Power` lệch phải mạnh, đuôi dài do nhóm card cao cấp. Nếu dựng
> mô hình tuyến tính trên thang gốc, vài card này sẽ chi phối kết quả, nên các mục sau dùng
> `ln(Max_Power)`; việc biến đổi này sẽ được kiểm tra lại qua phần dư ở mục hồi quy."

---

## 4. Bảng theo dõi tiến độ rà soát

Cập nhật trạng thái khi rà từng mục của bản cũ.

| Mục | File | Người phụ trách | Vấn đề chính cần sửa | Trạng thái |
|---|---|---|---|---|
| 1. Tổng quan | `sections/01_overview.tex` | | Một mục tiêu chính; bỏ xung nhịp khỏi mục tiêu | 🟨 Đã viết lại, chờ review |
| 2. Cơ sở lý thuyết → Kế hoạch phương pháp | `sections/02_background.tex` | | Bỏ chép công thức; bảng phương pháp; bỏ lý thuyết tỉ lệ thừa; lý do α | 🟨 Đã viết lại, chờ review |
| 3. Tiền xử lý | `sections/03_preprocessing.tex` | TV1 | Lý do giữ/bỏ cho từng quyết định; hệ quả bỏ `Core_Speed` | 🟨 Đã viết lại, chờ review |
| 4.1 Thống kê mô tả | `sections/04_descriptive.tex` | | Nhận xét 4 ý; hình đọc được; dấu phẩy thập phân; đoạn nối sang sàng lọc | 🟨 Đã viết lại, chờ review |
| 4 (mở đầu, sau 4.1) | file chính | | Đoạn sơ đồ "sàng lọc → mô hình" | ⬜ Chưa |
| 4.2 Một mẫu | `sections/05_1_one_sample.tex` | | Theo D1: gộp vào 4.1 (kiểm định t + CI, 2–3 câu) | ➡️ Gộp vào 4.1 |
| 4.2 Hai mẫu (cũ 4.3) | `sections/04_2_two_sample.tex`, `scripts/report_two_sample.py` | | Welch thang gốc: chênh 92,1 W, KTC theo cụm rộng gấp 3; ở cùng băng thông laptop thấp hơn ~40% (p cụm < 0,001) → đưa phân khúc vào mô hình | 🟨 Đã viết, chờ review |
| 4.3 ANOVA 1 yếu tố (cũ 4.4) | `sections/04_3_anova_one_way.tex`, `scripts/report_anova_one_way.py` | TV1 | ln P; Levene vi phạm → Welch + Kruskal đối chiếu; Games–Howell 9/10 cặp (Tukey khớp 10/10); loại bộ nhớ thêm 2,3 điểm R² sau ln B + phân khúc (p cụm < 0,001) → giữ làm ứng viên, 4.5 quyết định | 🟨 Đã viết, chờ review |
| 4.4 ANOVA 2 yếu tố (cũ 4.5) | `sections/04_4_anova_two_way.tex`, `scripts/report_anova_two_way.py` | TV1 | Type III SS trên $\ln P$ ($N=2067$); tương tác $p=0{,}007$ (mất ý nghĩa dưới SE cụm) → chuyển sang thử D2 ở 4.5 | ✅ Xong |
| 4.5 Hồi quy (cũ 4.6) | `sections/04_5_regression.tex`, `scripts/report_regression.py` | TV1 | Thử D2 ($p=0{,}0075 > 0{,}005$) và D3 ($\mathrm{VIF}(\ln B)=6{,}05>5$) → loại cả hai; đủ 6a/6b, 5-fold CV, dự báo mốc $75$\,W | ✅ Xong |
| 5. Kết luận | `sections/05_conclusion.tex` | TV1 | Trả lời thẳng câu hỏi chính, mức tin cậy, ý nghĩa thực tế, 6 hạn chế và 3 hướng mở rộng | ✅ Xong |
| Nguồn dữ liệu, code & Phụ lục | `Bao_cao_BTL.tex`, `sections/06_appendix.tex` | TV1 | Bổ sung mục Nguồn dữ liệu/code, Phụ lục A kỹ thuật tiền xử lý, đồng bộ trang bìa & bảng đóng góp 100% | ✅ Xong |
| Slide | `final/Slide_thuyettrinh/` | TV1 | Đồng bộ hoàn toàn theo `final/` ($n=2148$, bỏ $\ln F$, Q1--Q5, 6a/6b, D2/D3) | ✅ Xong |

Ký hiệu trạng thái: ⬜ Chưa · 🟨 Đang sửa · ✅ Xong

---

## 5. Đề xuất giữ / rút gọn / bỏ nội dung từ bản cũ (để cả nhóm xem và chốt)

Bản cũ dài 27 trang; mỗi bài kiểm định chạy thêm 2–3 phép đối chứng nên mạch chính bị chìm.
Đề xuất dùng bản cũ làm nguyên liệu và xét từng phần theo **một câu hỏi**:

> Phần này có làm thay đổi quyết định về mô hình hoặc câu trả lời cho câu hỏi chính không?

- **Có** → giữ trong thân báo cáo.
- **Chỉ xác nhận lại kết quả đã có** → rút còn 1 câu ("các kiểm tra đối chứng cho cùng kết
  luận"), chi tiết chuyển sang phụ lục.
- **Không phục vụ câu hỏi chính** → bỏ.

Không mất kết quả nào: phần rút gọn vẫn được nêu trong thân bài và đầy đủ ở phụ lục. Ước tính
thân báo cáo còn khoảng 15–18 trang.

### 5.1. Bảng đề xuất

Mỗi người xem phần mình phụ trách, ghi vào cột **Nhóm chốt** (✅ đồng ý · ❌ không đồng ý ·
✏️ đồng ý có sửa) và lý do ở cột **Ghi chú**.

| Phần cũ | Phụ trách | Giữ trong thân bài | Rút gọn / chuyển phụ lục | Bỏ | Nhóm chốt | Ghi chú |
|---|---|---|---|---|---|---|
| Mục 2 cũ (Cơ sở lý thuyết) | | Bảng kế hoạch phương pháp (đã viết lại) | Sơ đồ chương trình, bảng hàm Python → mục Nguồn dữ liệu & code | Toàn bộ công thức chép sách; lý thuyết kiểm định tỉ lệ (không bài nào dùng) | | |
| Mục 3 Tiền xử lý | TV1 | Từng quyết định lọc/bỏ kèm lý do; kiểm tra dữ liệu khuyết có ngẫu nhiên không; lý do bỏ `Core_Speed` | Chi tiết sửa lỗi "(xN)" và hai đẳng thức kiểm chứng vật lý → 1–2 câu, chi tiết ra phụ lục | Biến tạo ra mà không dùng (`texture_rate_per_watt`; kiểm tra lại `needs_aux_power`) | | |
| 4.1 Thống kê mô tả | | Phân phối P và ln P (căn cứ chọn thang log); boxplot theo phân khúc / hãng / loại bộ nhớ; ma trận tương quan (gợi ý đa cộng tuyến) | Bảng đặc trưng số dài | Code listing trong thân bài | | |
| 4.2 Kiểm định 1 mẫu | | Kiểm định t so với 75 W + khoảng tin cậy, viết ngắn; nối với dự báo ở 4.6 | Wilcoxon, thang log → 1 câu | Phần lặp lại thống kê mô tả | | |
| 4.3 Kiểm định 2 mẫu | | Welch + độ chênh và khoảng tin cậy; câu kết "⇒ đưa Laptop vào mô hình" | Mann–Whitney, ln P → 1 câu | Kiểm tra mức kiến trúc và từng hãng (mô hình có SE cụm đã xử lý) | | |
| 4.4 ANOVA 1 yếu tố | | ANOVA cổ điển + Tukey; η²; câu kết về loại bộ nhớ so với băng thông | Welch ANOVA, Kruskal–Wallis → 1 câu | — | | |
| 4.5 ANOVA 2 yếu tố | | Chỉ thang log (cùng thang với mô hình), Type III, Tukey cho tương tác | Thang gốc → 1 câu | Fisher's LSD (Tukey đã đủ; LSD không kiểm soát sai số toàn họ) | | |
| 4.6 Hồi quy | | Mô hình, SE cụm, VIF, đồ thị phần dư, R², kiểm định chéo, dự báo vài GPU so với ngưỡng 75 W | Cột SE OLS và HC3 trong bảng hệ số → chỉ giữ SE cụm | Kiểm định White nếu đã có Breusch–Pagan | | |
| Code trong từng mục (6 đoạn) | | — | Chuyển hết sang phụ lục | — | | |
| 5. Kết luận | | Viết lại thành câu trả lời cho câu hỏi chính + hạn chế + hướng tiếp | — | Bản liệt kê kết quả từng mục | | |

### 5.2. Các quyết định cần cả nhóm chốt trước khi sửa tiếp

> **Đánh số Mục 4 sau D1:** 4.1 Thống kê mô tả (có kiểm định một mẫu) · 4.2 Kiểm định hai mẫu ·
> 4.3 ANOVA một yếu tố · 4.4 ANOVA hai yếu tố · 4.5 Hồi quy bội. Các bảng ở mục 4 và 5 của file
> này vẫn ghi theo đánh số cũ (4.2–4.6) để dễ đối chiếu với bản cũ.


| # | Vấn đề | Lựa chọn | Ảnh hưởng | Nhóm chốt |
|---|---|---|---|---|
| D1 | **Đề bài có bắt buộc đủ các bài kiểm định không?** (1 mẫu, 2 mẫu, ANOVA, hồi quy) | (a) Bắt buộc → chỉ rút gọn, không bỏ bài nào · (b) Không bắt buộc → có thể gộp 4.2 vào 4.1 | Quyết định 4.2 giữ hay gộp | ✅ Đề tài **không bắt buộc**. Chốt (b): **gộp 4.2 vào 4.1** — kiểm định t một mẫu + khoảng tin cậy 95% viết 2–3 câu trong 4.1 (vì kết quả biết trước, không sàng lọc biến nào). Giữ 2 mẫu, ANOVA 1 yếu tố, ANOVA 2 yếu tố, hồi quy vì mỗi bài quyết định một biến/dạng mô hình. Mục 4 đánh số lại: 4.1 Mô tả (+1 mẫu), 4.2 Hai mẫu, 4.3 ANOVA 1 yếu tố, 4.4 ANOVA 2 yếu tố, 4.5 Hồi quy. Người vốn làm 4.2 nhận Kết luận + phần dự báo so với 75 W (hoặc kiểm chứng ngoài mẫu nếu còn giữ) |
| D2 | ANOVA 2 yếu tố cho thấy **tương tác hãng × phân khúc có ý nghĩa**, nhưng mô hình hồi quy không có số hạng tương tác | (a) Thêm tương tác vào mô hình (chạy lại code hồi quy) · (b) Giữ mô hình, kiểm tra và giải thích vì sao tương tác không còn khi đã kiểm soát thông số kỹ thuật | Mục 2, 4.5, 4.6, 5 | ✅ **Giữ mô hình không tương tác**, quyết định bằng dữ liệu: ANOVA 2 yếu tố trên ln P (4.4, α = 0,05) báo tương tác (p ≈ 0,007, η² ≈ 0,25%) → đưa vào xét ở 4.5; trong hồi quy với SE cụm, Nvidia×Laptop p ≈ 0,007 > 0,005, R² chỉ tăng 0,8725 → 0,8746 → bỏ khỏi mô hình chính, báo mô hình có tương tác như kiểm tra độ nhạy. Ghi rõ khác bản cũ (2057 dòng, thang gốc báo có tương tác). Số liệu kiểm tra nhanh ngày 13/12, sẽ sinh lại bằng script ở 4.4/4.5 |
| D3 | **Loại bộ nhớ** có trong ANOVA 1 yếu tố nhưng không có trong mô hình | (a) Giải thích là trùng thông tin với băng thông/tiến trình và kiểm chứng (VIF hoặc thử thêm vào mô hình) · (b) Thêm vào mô hình | Mục 2, 4.4, 4.6 | ✅ **Không đưa vào mô hình chính.** 4.3 kiểm định ANOVA trên ln P; 4.5 thử thêm loại bộ nhớ vào mô hình một lần để kiểm chứng nó không còn ý nghĩa khi đã có băng thông và phân khúc (4.1: DDR3 phản ánh phân khúc giá) |
| D4 | **TMUs**: Mục 3 cũ xếp vào biến giải thích nhưng mô hình không dùng | (a) Ghi vào bảng biến ứng viên kèm lý do không đưa vào mô hình · (b) Sửa Mục 3 | Mục 1.4, 3 | ✅ Kết hợp: Mục 3 chia biến theo vai trò (TMUs là biến kiểm tra dữ liệu), Mục 1.4 thêm một câu |
| D5 | **Mức ý nghĩa**: sàng lọc α = 0,05, mô hình cuối α = 0,005 (khớp code hiện tại) | (a) Giữ hai mức như Mục 2 đã viết · (b) Thống nhất một mức (phải chạy lại code) | Mục 2 và mọi mục kiểm định | ✅ **Giữ hai mức**: α = 0,05 cho Q1 và sàng lọc, α = 0,005 cho mô hình cuối (lý do ở Mục 2.5) |
| D6 | **Số dòng không khớp**: Mục 3 ghi 2057 dòng, `regression_numbers.tex` trên nhánh tổng hợp là `RegN = 1837` | Kiểm tra lại script hồi quy và dữ liệu đầu vào | Mục 4.6 | ✅ Đã giải quyết: 1837 là số của mô hình cũ còn `Core_Speed`; `main` đã chạy lại cho `RegN = 2057`. Mục 4.6 lấy file từ `main` |
| D7 | **91 dòng đủ biến mô hình vẫn bị loại** vì thiếu `TMUs` (63) hoặc năm phát hành (28), là các biến không vào mô hình | (a) Giữ 2057 dòng, nêu thành hạn chế (Mục 3.4 đang viết vậy) · (b) Sửa bước lọc chỉ bắt buộc biến mô hình → 2148 dòng, chạy lại toàn bộ code và mọi số liệu | Mục 3, toàn bộ Mục 4 | ✅ (b) **2148 dòng**: bước 5 chỉ bắt buộc biến phân tích dùng; `TMUs`, `texture_rate_per_watt`, năm phát hành được phép thiếu. Lấy lại 63 card Nvidia thiếu TMUs (44 laptop đời cũ) và 28 card không ghi năm. Sai lệch Nvidia−AMD do bỏ dòng giảm từ 4,1 W xuống 0,1 W. Code sửa trong `final/src/gpu_power_final/preprocess.py` (bản trên `main` chưa đổi) |
| D8 | **Nhãn ATI**: cả 77 card "ATI" là Radeon RX 460/470/480 (2016, AMD Polaris), nguồn dữ liệu gán nhãn theo tên cũ | (a) Gộp vào AMD, chạy lại · (b) Giữ nhãn gốc, ghi rõ và diễn giải là dòng RX 400 | Mục 1.3, 1.4, 3, 4.1, 4.5, 4.6 | ✅ (b) Giữ nhãn gốc để tôn trọng dữ liệu; Mục 1.3 giải thích, hệ số ATI ở 4.6 đọc là chênh lệch của dòng RX 400 |
| D9 | **Thang đo ở bước sàng lọc** | — | Mục 2.2, Bảng 3, 4.1–4.5 | ✅ Q1, Q2 trên thang gốc (mốc 75 W, chênh lệch W dễ đọc; Welch không cần phương sai đều); Q3, Q4, Q5 trên ln P. ANOVA một yếu tố (4.4) phải chạy lại trên ln P |
| D10 | **Kiểm chứng ngoài mẫu với GPU 2018–2025** (kế hoạch ban đầu) | (a) Thêm mục 4.6 · (b) Bỏ | Mục 1–2, tên đề tài | ✅ (b) Bỏ: báo cáo giữ một câu hỏi chính trên dữ liệu 2003–2017; Mục 2.6 đã nêu kết luận không tự áp dụng cho thế hệ sau. Tên trên bìa trong `final/` vốn không có vế ngoài mẫu nên giữ nguyên |

