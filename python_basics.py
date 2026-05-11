def tinh_giai_thua(n):
    """Tính giai thừa của một số nguyên dương n"""
    if n < 0:
        return "Số n phải là số nguyên dương"
    elif n == 0 or n == 1:
        return 1
    else:
        result = 1
        for i in range(2, n + 1):
            result *= i
        return result

def tinh_trung_binh(day_so):
    """Tính giá trị trung bình của một dãy số"""
    if not day_so:
        return 0
    return sum(day_so) / len(day_so)

if __name__ == "__main__":
    print("--- BÀI TẬP PYTHON CƠ BẢN ---")
    
    # 1. Tính giai thừa
    try:
        n = int(input("Nhập số nguyên dương n để tính giai thừa (vd: 5): "))
        print(f"-> Giai thừa của {n} là: {tinh_giai_thua(n)}\n")
    except ValueError:
        print("-> Lỗi: Vui lòng nhập một số nguyên!\n")
    
    # 2. Tính trung bình dãy số
    input_str = input("Nhập một dãy số cách nhau bởi dấu phẩy (vd: 10, 20, 30): ")
    try:
        # Tách chuỗi theo dấu phẩy, loại bỏ khoảng trắng và chuyển thành số nguyên
        day_so = [float(x.strip()) for x in input_str.split(',')]
        print(f"-> Trung bình của dãy số {day_so} là: {tinh_trung_binh(day_so)}")
    except ValueError:
        print("-> Lỗi: Dãy số nhập vào không hợp lệ!")
