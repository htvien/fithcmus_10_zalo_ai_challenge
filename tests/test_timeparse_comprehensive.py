"""Bộ kiểm thử toàn diện >= 80 mẫu biểu thức thời gian theo yêu cầu Giai đoạn 4 F1."""
import pytest
from datetime import date
from datamate.timeparse import extract_time_specs, resolve

AS_OF = date(2026, 8, 15)

TEST_CASES = [
  "th9/25 dthu bao nhieu",
  "T7/2025 quan ban duoc may don",
  "tháng 3 năm 2026 doanh thu bn",
  "11-2025 don hang ra sao",
  "3-2026 co bao nhieu don",
  "02/2026 ban duoc bn tien",
  "quý 3/2026 ban duoc bao nhieu",
  "q3 co may don",
  "Q1/2026 tiem co tat ca bao nhieu don?",
  "tuần 3 tháng 4 ban duoc bn",
  "từ 3/1 đến 7/1 co bao nhieu don",
  "30 ngày gần nhất dthu bn",
  "Thangs nay NV001 ban duoc bao nhieeu tien roi?",
  "Doanh thu bữa ni của tiệm được bao nhiêu?",
  "Đầu năm tới chừ quán được tổng cộng mấy đơn rồi?",
  "số đơn quys 3/2025 là nhiêu",
  "tu 1/2025 den 6/2025 co bao nhieu don",
  "3 thang lien tiep ket thuc vao thang 5/2025",
  "Th6/2025 khách có từ 4 đơn trở lên chiếm mấy %",
  "Kể giúp dthu 3 tháng liền từ T4/2025 tới T6/2025",
  "tuan truoc ban duoc may don",
  "thang truoc dthu la bao nhieu",
  "nam nay ban duoc may don",
  "nam ngoai doanh thu bnhiu",
  "hom qua may don",
  "hom kia ban duoc bao nhieu",
  "tinh den het ngay 15/08/2026 no bao nhieu",
  "tuan nay co bao nhieu khach",
  "tháng này tổng giá trị các phiếu nhập hàng là bao nhiu",
  "Thuốc có hoạt chất Natri clorid tháng này bán được tổng cộng bao nhiêu tiền?",
  "Tổng doanh thu trong ngày hôm nay là bao nhiêu?",
  "tỉ lệ huỷ đơn tháng 6/2025 là nhiêu %",
  "thang 7/2026 co bao nhiu don co dthu tu 55.000 dong tro len",
  "Tháng 7/2025 mặt hàng Otrivin 0,1% xịt mũi chai 10ml bán được tổng cộng bao nhiêu chai?",
  "trong thang 10/2025, ti le don huy la bnhiu %",
  "Trong tháng 1/2025, Mì Omachi sườn hầm nhập vào giá bình quân một thùng là bao nhiêu ạ?",
  "trong tổng doanh thu tháng 7/2025, phần của thuốc kê đơn là bao nhiêu phần trăm",
  "Tháng 5/2025 cửa hàng bán đc tổng cộng bao nhiêu tiền?",
  "thang 6/2025 hang nao chay nhat",
  "dthu các đơn bán qua ddieenj thoại tháng 1/2025 bằng bnhiu % tổng doanh thu tháng 1/2025",
  "đếm số đơn đã huỷ trong tháng 12/2025",
  "check gium hnay cua hang co bao nhiu don",
  "thang 9/2025 cua hang co bnhiu % don bi huy",
  "tháng này cửa hàng đã chở giao bao nhiêu đợt hàng cho khách nhỉ",
  "dthu 3 tháng liền nhau kết thúc ở tháng 6/2025 là bao nhiêu mỗi tháng, từ tháng cũ đến tháng mới",
  "Tính đến hết ngày 19/08/2026, có bao nhiêu khách còn nợ cửa hàng?",
  "3 mặt hàng bán chạy nhất tuần này là những mặt hàng nào?",
  "Ngày 14/07/2025 cửa hàng bán Cà phê muối (L) với đơn giá bao nhiêu một ly?",
  "gia ban mot ly soda chanh day (m) vao ngay 01/12/2025 la bn",
  "tổng dthu trong ngày hôm nay là bao nhiêu vaayj",
  "Cho tôi biết dthu 30 ngày gần nhất",
  "Doanh thu tháng 4/2026 bao nhiêu?",
  "Tháng 5/2026 giá nhập bình quân một hộp Bánh croissant là bao nhiêu vậy?",
  "Tính đến hết ngày 25/05/2026, khách hàng còn nợ cửa hàng tổng cộng bao nhiêu tiền?",
  "Cho hỏi tổng doanh thu quý 2/2026 là bao nhiêu?",
  "tháng 5/2026 cửa hàng có nhiêu % đơn bị huỷ",
  "thang 7/2025, cac khach thuoc nhom than thiet mua tong cong bao nhiu tien hang",
  "Cho hỏi tuần trước riêng ca chiều bán được tổng cộng bao nhiêu tiền?",
  "Doanh thu trung bình trên một đơn tháng 3/2025 là bao nhiêu ạ?",
  "Tháng 6/2026 khách mua từ 4 đơn trở lên chiếm bao nhiêu % số khách đã mua nhỉ?",
  "Cho hỏi số đơn bị huỷ trong tháng 8 năm 2025 là bao nhiêu?",
  "Top 3 sp bán nhiều nhất tháng 3 năm 2026 là những gì?",
  "Trong tháng 11/2025, tỉ lệ đơn huỷ là bao nhiêu phần trăm?",
  "Từ ngày 16/03/2025, Fugacar 500mg hộp 1 viên tăng giá lên 23.000đ. So 7 ngày kể từ ngày 16/03/2025 với 7 ngày ngay trước đó, số viên bán ra thay đổi bao nhiêu phần trăm nhỉ?",
  "Xem giúp tháng 2/2026 nhóm hải sản chiếm bao nhiêu % doanh thu?",
  "tháng 5/2025 hàng nào bán chạy nhất",
  "tháng 8/2025 quán bán đc bn ly size m",
  "coi gium trong thang 5 nam 2025 cua hang ban duoc may kg thep cuon phi 6 hoa phat",
  "Quý 4/2025 cửa hàng có bao nhiêu đơn hàng ạ?",
  "trong thang 2/2025, ti le don huy la bao nhieu %",
  "thang 3/2026 hang nuoc ep dua hau (l) thu ve bao nhieu tien ha",
  "trong thang 9/2025, cua hang co may don o trang thai huy",
  "Tháng 9/2025 top 5 hàng bán chạy nhất là gì?",
  "cho hoi dem so don da huy trong thang 2/2026",
  "Tháng 2/2026 có bao nhiêu đơn hàng bị huỷ?",
  "Ca chiều tuần trước doanh thu được bao nhiêu?",
  "tieenf bán má heo nướng nước mắm tháng 9/2025 là nhiêu",
  "gias trị trung bình một đơn thangs 4/2026 là bao nhiêu",
  "so cùng kỳ năm trước, doanh thu thangs 5/2026 tawng/giamr mấy %",
  "xem giup ngay nao trong thang 2/2025 dthu cao nhat",
  "Giúp mình đếm số đợt giao hàng trong tháng 1/2026.",
  "Giá trị trung bình một đơn tháng 10/2025 là bao nhiêu nhỉ?",
  "dthu 3 tháng liền nhau kết thúc ở tháng 12/2025 là bao nhiêu mỗi tháng, từ tháng cũ đến tháng mới?",
  "Doanh thu ngày nào cao nhất trong tháng 7 năm 2026?",
  "trong tong doanh thu thang nay, phan cua khach nhom than thiet la may %",
  "Cho hỏi doanh thu ngày nào cao nhất trong tháng 3 năm 2025?",
  "tong revenue trong ngay hom nay la bao nhiu",
  "thang 10/2025 cac mat hang nhom tra sua thu duoc total bn tien",
  "Cho mình hỏi ngày 19/03/2026 cửa hàng bán Nước kiềm Ion Life 19L với đơn giá bao nhiêu một bình?",
  "e bua qua cua hang ban duoc may don",
  "tháng này, dthu các ddown trả bằng cod và các đơn trả bằng tm mỗi loại bao nhiêu",
  "Tháng 6/2025 có mấy ngày doanh thu đạt 9.800.000 đồng trở lên?",
  "Hôm nay bán được mấy đơn hàng?",
  "Trung bình mỗi đơn tuần trước mang về bao nhiêu dthu?",
  "ê trung bình mỗi đơn tuần trc mang về bao nhiu dthu",
  "gia ban mot goi mi hao hao tom chua cay vao ngay 21/04/2026 la bnhiu ta",
  "trong so khach da mua hang thang 7/2026, bnhiu % mua tu 8 don tro len",
  "Trong giai đoạn từ 20/10/2025 đến hết 26/10/2025, bao nhiêu mặt hàng bị ế nhỉ?",
  "cho hỏi so số viên magne-B6 corbière hộp 5 vỉ x 10 viên bán ra trong 7 ngày kể từ ngày 29/11/2025, ngày tăng giá lên 2.200đ, vs 7 ngày ngay trước ngày đó: tăng hay giảm bao nhiu %",
  "hom qua cua hang ban duoc bao nhiu tien"
]

@pytest.mark.parametrize("q", TEST_CASES)
def test_timeparse_deterministic_and_stable(q):
    specs1 = extract_time_specs(q)
    specs2 = extract_time_specs(q)
    assert len(specs1) > 0, f"Không trích xuất được time spec cho câu: {q}"
    assert specs1 == specs2, f"Không tất định giữa 2 lần parse: {q}"
    t1 = [f for f in specs1 if f["spec"]["kind"] not in ("same_period_last_year", "compare_prev")]
    t2 = [f for f in specs2 if f["spec"]["kind"] not in ("same_period_last_year", "compare_prev")]
    if t1:
        p1 = resolve(t1[0]["spec"], AS_OF)
        p2 = resolve(t2[0]["spec"], AS_OF)
        assert p1 == p2, f"Resolve không tất định cho câu: {q}"
        assert p1.start <= p1.end, f"Kỳ start <= end cho câu: {q}"
