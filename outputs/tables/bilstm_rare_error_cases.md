# PHÂN TÍCH LỖI NHÁNH 1 (BiLSTM-CharLSTM-CRF) — TUẦN 5

## PhoNER_COVID19 (Word) (3,000 câu test)

- **Tổng số sự kiện lỗi:** `1166`
- **Phân bố nhóm lỗi:** Bỏ sót (`missed`): **417** (35.76%) | Dự đoán thừa (`spurious`): **297** (25.47%) | Sai biên (`boundary`): **283** (24.27%) | Nhầm loại (`type_confusion`): **169** (14.49%)
- **Cặp nhầm loại phổ biến nhất:** `ORGANIZATION -> LOCATION` (86), `LOCATION -> ORGANIZATION` (36), `NAME -> LOCATION` (12), `PATIENT_ID -> DATE` (5), `LOCATION -> NAME` (5)

### Ví dụ câu dự đoán sai ở nhóm thực thể hiếm / khó

#### `ORGANIZATION`
- **`phoner_word_test_00001`** (`type_confusion`): Gold=`Bệnh_viện Chợ_Rẫy` (`ORGANIZATION`) vs. Pred=`Bệnh_viện Chợ_Rẫy` (`LOCATION`)  
  > Bác_sĩ Trần_Thanh_Linh , từ Bệnh_viện Chợ_Rẫy chi_viện phụ_trách đơn_nguyên hồi_sức tích_cực , cho biết " bệnh_nhân 416 " vẫn đang duy_trì ECMO , thở máy , hiện xơ phổi rất nhiều .
- **`phoner_word_test_00060`** (`type_confusion`): Gold=`Khoa_Chấn thương chỉnh_hình bệnh_viện Xanh_Pôn` (`ORGANIZATION`) vs. Pred=`bệnh_viện Xanh_Pôn` (`LOCATION`)  
  > Khoa_Chấn thương chỉnh_hình bệnh_viện Xanh_Pôn tối 30/3 hoạt_động sau gần hai ngày cách_ly và 11 người liên_quan " bệnh_nhân 175 " xét_nghiệm âm_tính .
- **`phoner_word_test_00068`** (`type_confusion`): Gold=`Công_an huyện Bá_Thước` (`ORGANIZATION`) vs. Pred=`Công_an huyện Bá_Thước` (`LOCATION`)  
  > Phòng Cảnh_sát giao_thông Công_an tỉnh Thanh_Hoá đã phối_hợp Công_an huyện Bá_Thước rà_soát , đưa 15 người có_mặt trên xe_khách đến Bệnh_viện Đa_khoa Bá_Thước để cách_ly , theo_dõi .
- **`phoner_word_test_00072`** (`type_confusion`): Gold=`Bệnh_viện Nhiệt_đới trung_ương 2` (`ORGANIZATION`) vs. Pred=`Bệnh_viện Nhiệt_đới trung_ương 2` (`LOCATION`)  
  > Ngày 28 - 8 , Trung_tâm CDC xét_nghiệm ( lần 3 ) dương_tính với SARS - CoV - 2 , bệnh_nhân được chuyển tới Bệnh_viện Nhiệt_đới trung_ương 2 .
- **`phoner_word_test_00073`** (`type_confusion`): Gold=`Khoa_Y học Nhiệt_đới` (`ORGANIZATION`) vs. Pred=`Khoa_Y học Nhiệt_đới của Bệnh_viện Đà_Nẵng` (`LOCATION`)  
  > Ngày 27/7 , bệnh_nhân xét_nghiệm dương_tính với nCoV , được chuyển sang Khoa_Y học Nhiệt_đới của Bệnh_viện Đà_Nẵng lúc 23h30 cùng ngày .

#### `SYMPTOM_AND_DISEASE`
- **`phoner_word_test_00001`** (`missed`): Gold=`xơ phổi rất nhiều` (`SYMPTOM_AND_DISEASE`) vs. Pred=`` (`O`)  
  > Bác_sĩ Trần_Thanh_Linh , từ Bệnh_viện Chợ_Rẫy chi_viện phụ_trách đơn_nguyên hồi_sức tích_cực , cho biết " bệnh_nhân 416 " vẫn đang duy_trì ECMO , thở máy , hiện xơ phổi rất nhiều .
- **`phoner_word_test_00006`** (`boundary`): Gold=`sức_khoẻ suy_kiệt` (`SYMPTOM_AND_DISEASE`) vs. Pred=`suy_kiệt` (`SYMPTOM_AND_DISEASE`)  
  > Khi vào khoa , các bác_sĩ nhận_định tình_trạng viêm phổi trên bệnh_nhân 64 tuổi tuổi , sức_khoẻ suy_kiệt .
- **`phoner_word_test_00016`** (`boundary`): Gold=`tràn khí màng phổi đã dẫn_lưu` (`SYMPTOM_AND_DISEASE`) vs. Pred=`tràn khí màng phổi` (`SYMPTOM_AND_DISEASE`)  
  > Trước đó , khi điều_trị tại hai bệnh_viện ở Đà_Nẵng , bệnh_nhân viêm phổi nặng trên 10 năm , tràn khí màng phổi đã dẫn_lưu .
- **`phoner_word_test_00023`** (`missed`): Gold=`ung_thư gan` (`SYMPTOM_AND_DISEASE`) vs. Pred=`` (`O`)  
  > Các ca tiên_lượng nặng gồm bà_cụ 88 tuổi bị tai_biến mạch_máu não , bệnh_nhân người Thuỵ_Điển 64 tuổi ung_thư máu , và bệnh_nhân 71 tuổi người Vĩnh_Phúc ung_thư gan .
- **`phoner_word_test_00039`** (`missed`): Gold=`COPD` (`SYMPTOM_AND_DISEASE`) vs. Pred=`` (`O`)  
  > Ông có tiền_sử bị phổi tắc_nghẽn mạn_tính ( COPD ) và u ác niệu_quản đã phẫu_thuật cách đây hai năm .

#### `TRANSPORTATION`
- **`phoner_word_test_00022`** (`missed`): Gold=`SE7` (`TRANSPORTATION`) vs. Pred=`` (`O`)  
  > 3 . Những người đi chuyến tàu 23h ngày 21 - 7 , số_hiệu SE7 từ thành_phố Đà_Nẵng đến thành_phố Quảng_Ngãi .
- **`phoner_word_test_00139`** (`type_confusion`): Gold=`43B 011.65` (`TRANSPORTATION`) vs. Pred=`43B` (`PATIENT_ID`)  
  > Cụ_thể , chuyến xe bus mang biển số 43B 011.65 từ Đà_Nẵng về Quế_Sơn , xuất bến lúc 16h ngày 25 - 7 .
- **`phoner_word_test_00205`** (`type_confusion`): Gold=`72 LD - 005 . 40` (`TRANSPORTATION`) vs. Pred=`005` (`PATIENT_ID`)  
  > Tại đây , ông T. đi xe_khách giường_nằm Hoà_Hiệp ( biển số 72 LD - 005 . 40 ) về TP Vị_Thanh .
- **`phoner_word_test_00286`** (`type_confusion`): Gold=`tàu Nippon_Maru` (`TRANSPORTATION`) vs. Pred=`tàu Nippon_Maru` (`LOCATION`)  
  > Ngày 30/8 , anh đi tàu Nippon_Maru từ Nhật_Bản nhập cảng Nha_Trang , được cách_ly ngay sau nhập_cảnh , lấy mẫu tại Khánh_Hoà gửi Viện Pasteur_Nha_Trang xét_nghiệm .
- **`phoner_word_test_00381`** (`type_confusion`): Gold=`tàu IPANEMA` (`TRANSPORTATION`) vs. Pred=`tàu IPANEMA` (`ORGANIZATION`)  
  > Theo Bộ Y_tế , bệnh_nhân mới nhất_là nam_giới 40 tuổi , quốc_tịch Myanmar , thuỷ_thủ tàu IPANEMA .

#### `NAME`
- **`phoner_word_test_00064`** (`missed`): Gold=`Oanh` (`NAME`) vs. Pred=`` (`O`)  
  > Oanh là nhân_viên quán rượu tại Bangkok ( Thái_Lan ) , tiếp_xúc với nhiều người không đeo khẩu_trang .
- **`phoner_word_test_00155`** (`missed`): Gold=`Khánh` (`NAME`) vs. Pred=`` (`O`)  
  > Khoảng 8h30 ngày 6/8 , tổ công_tác phòng , chống Covid - 19 xã Thạch_Đài đi kiểm_tra , đến nhà Khánh ở thôn Kỳ_Phong song nam_sinh không ở nhà .
- **`phoner_word_test_00300`** (`missed`): Gold=`Cường` (`NAME`) vs. Pred=`` (`O`)  
  > Theo Trung_tâm kiểm_soát bệnh_tật ( CDC ) Hà_Tĩnh , 5 người ở huyện Kỳ_Anh và thành_phố Hà_Tĩnh đi chung xe_khách với Cường cũng được lấy mẫu xét_nghiệm nCoV .
- **`phoner_word_test_00310`** (`missed`): Gold=`Kim_Ju_Deok` (`NAME`) vs. Pred=`` (`O`)  
  > Ông Kim_Ju_Deok , 35 tuổi , từ Việt_Nam trở về Hàn_Quốc bị giữ lại ở sân_bay do sốt nhẹ , kết_quả xét_nghiệm lần một dương_tính với nCoV .
- **`phoner_word_test_00339`** (`missed`): Gold=`Duyên` (`NAME`) vs. Pred=`` (`O`)  
  > Tối 6/2 , Duyên trở_thành bệnh_nhân thứ 12 nhiễm nCoV ở Việt_Nam .

#### `JOB`
- **`phoner_word_test_00064`** (`missed`): Gold=`nhân_viên quán rượu` (`JOB`) vs. Pred=`` (`O`)  
  > Oanh là nhân_viên quán rượu tại Bangkok ( Thái_Lan ) , tiếp_xúc với nhiều người không đeo khẩu_trang .
- **`phoner_word_test_00078`** (`boundary`): Gold=`giáo_viên` (`JOB`) vs. Pred=`giáo_viên Eschool` (`JOB`)  
  > Ca bệnh 157 ( bệnh_nhân 157 ) : Bệnh_nhân nữ , quốc_tịch Anh , 31 tuổi , giáo_viên Eschool - Eclass , hiện ngụ tại đường Tôn_Đản , phường 13 , quận 4 , TP.HCM.
- **`phoner_word_test_00132`** (`missed`): Gold=`nội_trợ` (`JOB`) vs. Pred=`` (`O`)  
  > Trường_hợp 2 ( bệnh_nhân số 440 ) : nữ 40 tuổi , ở thôn Hoà_Hữu_Tây , xã Đại_Hồng , huyện Đại_Lộc , tỉnh Quảng_Nam , là nội_trợ .
- **`phoner_word_test_00195`** (`missed`): Gold=`du_học_sinh` (`JOB`) vs. Pred=`` (`O`)  
  > Những người ra viện chủ_yếu là du_học_sinh về nước , cách_ly tập_trung ngay tại các đơn_vị quân_đội , gồm bệnh_nhân số 164 , 165 , 180 , 181,182 , 230 , 240 .
- **`phoner_word_test_00238`** (`missed`): Gold=`sinh_viên` (`JOB`) vs. Pred=`` (`O`)  
  > 5 . Nữ bệnh_nhân số 455 , sinh_viên ngành Điều_dưỡng - khoa Y trường Đại_Học Đông Á.

## VLSP 2016 (Word) (1,872 câu test)

- **Tổng số sự kiện lỗi:** `191`
- **Phân bố nhóm lỗi:** Bỏ sót (`missed`): **38** (19.9%) | Dự đoán thừa (`spurious`): **48** (25.13%) | Sai biên (`boundary`): **52** (27.23%) | Nhầm loại (`type_confusion`): **53** (27.75%)
- **Cặp nhầm loại phổ biến nhất:** `ORG -> LOC` (19), `LOC -> ORG` (16), `LOC -> PER` (7), `PER -> LOC` (5), `LOC -> MISC` (3)

### Ví dụ câu dự đoán sai ở nhóm thực thể hiếm / khó

#### `ORG`
- **`vlsp_word_test_00018`** (`type_confusion`): Gold=`chi_hội bảo_trợ bệnh_nhân nghèo Thiện_Nhân` (`ORG`) vs. Pred=`Thiện_Nhân` (`LOC`)  
  > 800 triệu đồng là số tiền quyên_góp được ngay trong buổi ra_mắt chi_hội bảo_trợ bệnh_nhân nghèo Thiện_Nhân vào sáng 21-3 , tại khách_sạn Majestic , TP. HCM .
- **`vlsp_word_test_00031`** (`spurious`): Gold=`` (`O`) vs. Pred=`Hội Phụ_nữ xã` (`ORG`)  
  > Không cần lật sổ_tay , chị Nguyễn Thị Huệ , Chủ_tịch Hội Phụ_nữ xã thuộc nằm lòng từng ấp , từng gia_đình … có người lấy chồng Đài_Loan .
- **`vlsp_word_test_00069`** (`type_confusion`): Gold=`quận 1` (`ORG`) vs. Pred=`quận 1` (`LOC`)  
  > Cùng các đồng_đẳng_viên ( ĐĐV ) quận 1 , chúng_tôi đến khu công_viên 30-4 ( TP. HCM ) .
- **`vlsp_word_test_00184`** (`type_confusion`): Gold=`Đông_Du` (`ORG`) vs. Pred=`Đông_Du` (`LOC`)  
  > Anh được du_học Nhật với sự trợ_giúp của Đông_Du ...
- **`vlsp_word_test_00350`** (`type_confusion`): Gold=`VKSND tỉnh Bến_Tre` (`ORG`) vs. Pred=`tỉnh Bến_Tre` (`LOC`)  
  > VKSND tỉnh Bến_Tre kháng_nghị .

#### `MISC`
- **`vlsp_word_test_00741`** (`boundary`): Gold=`Nhật` (`MISC`) vs. Pred=`người Nhật` (`MISC`)  
  > " Nhật_Bản đã phát_triển , người Nhật bắt_đầu chê những công_việc dơ_bẩn , nguy_hiểm và nặng_nhọc " .
