import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import kagglehub
from kagglehub import KaggleDatasetAdapter
import os

# Đường dẫn lưu các artifact hình ảnh
artifact_dir = r"C:\Users\Vivobook\.gemini\antigravity\brain\d1b06f6f-e5d9-4870-8c35-d6a1a3e23f92"

def main():
    print("1. Đang tải dữ liệu...")
    file_path = "Financial Statement Anomaly Dataset.csv"
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "zara2099/financial-statement-anomaly-dataset",
        file_path,
    )

    print(f"Dữ liệu có {df.shape[0]} dòng và {df.shape[1]} cột.")
    
    print("\n2. Kiểm tra dữ liệu bị thiếu (Missing Values):")
    missing_data = df.isnull().sum()
    print(missing_data[missing_data > 0])
    
    # Giả định: Loại bỏ các dòng có giá trị NA để đơn giản hóa quá trình (nếu có)
    df = df.dropna()
    
    print("\n3. Tiền xử lý & Chuẩn hóa...")
    # Tách Features (X) và Label (y)
    # Cột 'Financial_Status' thường là Label
    if 'Financial_Status' in df.columns:
        X = df.drop(columns=['Financial_Status'])
        y = df['Financial_Status']
    else:
        # Nếu không có Label, lấy tất cả làm features (trừ các cột không phải số nếu có)
        X = df.select_dtypes(include=[np.number])
        y = None
        
    X_numeric = X.select_dtypes(include=[np.number])
    feature_names = X_numeric.columns.tolist()

    # Standardization (Chuẩn hóa trung bình 0, phương sai 1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_numeric)

    print("\n[KIỂM TRA ĐIỀU KIỆN PCA]")
    try:
        from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
        chi_square_value, p_value = calculate_bartlett_sphericity(X_scaled)
        print(f"(-) Bartlett's test p-value: {p_value}")
        kmo_all, kmo_model = calculate_kmo(X_scaled)
        print(f"(-) KMO score: {kmo_model}")
    except Exception as e:
        print(f"Không thể kiểm tra KMO/Bartlett: {e}")

    print("\n4. Đang chạy Phân tích thành phần chính (PCA)...")
    # Chúng ta sẽ giữ lại các component đủ để giải thích cấu trúc dữ liệu
    pca = PCA()
    pca.fit(X_scaled)
    
    # Tính toán độ biến thiên giải thích được (Explained Variance)
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    
    print("\nTỷ lệ phương sai giải thích được của từng thành phần (Explained Variance Ratio):")
    for i, var in enumerate(explained_variance):
        print(f"PC{i+1}: {var:.4f} ({cumulative_variance[i]:.4f} cumulative)")
        
    # Lấy 2 components chính để vẽ biểu đồ
    pca_2d = PCA(n_components=2)
    X_pca_2d = pca_2d.fit_transform(X_scaled)
    
    print("\nTrọng số (Loadings) của 2 thành phần chính đầu tiên:")
    loadings = pd.DataFrame(
        pca_2d.components_.T, 
        columns=['PC1', 'PC2'], 
        index=feature_names
    )
    print(loadings)
    
    # Tạo bảng PCA Component để vẽ
    pca_df = pd.DataFrame(data=X_pca_2d, columns=['PC1', 'PC2'])
    if y is not None:
        pca_df['Status'] = y.values
        
    # Vẽ và lưu biểu đồ Cumulative Explained Variance
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(explained_variance) + 1), cumulative_variance, marker='o', linestyle='--')
    plt.title('Cumulative Explained Variance by PCA Components')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(artifact_dir, 'pca_variance.png'))
    plt.close()
    
    # Vẽ và lưu biểu đồ Scatter Plot của 2 thành phần chính
    plt.figure(figsize=(10, 8))
    if 'Status' in pca_df.columns:
        sns.scatterplot(
            x='PC1', y='PC2', 
            hue='Status', 
            palette='viridis',
            data=pca_df, alpha=0.7
        )
    else:
        sns.scatterplot(x='PC1', y='PC2', data=pca_df, alpha=0.7)
    plt.title('PCA of Financial Statement Data (2 Components)')
    plt.xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]:.2%} Variance)")
    plt.ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]:.2%} Variance)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(artifact_dir, 'pca_scatter.png'))
    plt.close()
    
    print(f"\n[Hoàn Tất] Đã lưu 2 biểu đồ: pca_variance.png và pca_scatter.png vào thư mục artifact.")

if __name__ == "__main__":
    main()
