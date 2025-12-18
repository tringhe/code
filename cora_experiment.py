import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_dense_adj
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os

# Thiết lập cấu hình để biểu đồ hiển thị đẹp hơn
sns.set_theme(style="whitegrid")

# ==========================================
# 1. CHUẨN BỊ DỮ LIỆU (DATA PREPARATION)
# ==========================================
def load_data():
    print("--- 1. Đang tải bộ dữ liệu Cora... ---")
    # Tải bộ dữ liệu Cora về thư mục hiện tại
    dataset = Planetoid(root='.', name='Cora')
    data = dataset[0]
    print(f"Số lượng nút (Nodes): {data.num_nodes}")
    print(f"Số lượng cạnh (Edges): {data.num_edges}")
    print(f"Số lượng đặc trưng (Features): {dataset.num_features}")
    print(f"Số lượng lớp (Classes): {dataset.num_classes}")
    return dataset, data

# ==========================================
# 2. ĐỊNH NGHĨA MÔ HÌNH (MODEL DEFINITION)
# ==========================================

# --- Mô hình 1: MLP (Chỉ dùng đặc trưng nút) ---
class MLP(torch.nn.Module):
    def __init__(self, dim_in, dim_h, dim_out):
        super().__init__()
        self.linear1 = Linear(dim_in, dim_h)
        self.linear2 = Linear(dim_h, dim_out)

    def forward(self, x, adjacency=None): 
        # MLP không sử dụng adjacency, tham số này chỉ để tương thích hàm train
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.linear2(x)
        return F.log_softmax(x, dim=1)

# --- Mô hình 2: Vanilla GNN (Đặc trưng + Cấu trúc) ---
class VanillaGNNLayer(torch.nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.linear = Linear(dim_in, dim_out, bias=False)

    def forward(self, x, adjacency):
        # Bước 1: Biến đổi đặc trưng tuyến tính (Feature Transformation)
        x = self.linear(x)
        # Bước 2: Tổng hợp hàng xóm (Neighborhood Aggregation)
        # Nhân ma trận kề (adjacency) với ma trận đặc trưng (x)
        x = torch.sparse.mm(adjacency, x)
        return x

class VanillaGNN(torch.nn.Module):
    def __init__(self, dim_in, dim_h, dim_out):
        super().__init__()
        self.gnn1 = VanillaGNNLayer(dim_in, dim_h)
        self.gnn2 = VanillaGNNLayer(dim_h, dim_out)

    def forward(self, x, adjacency):
        h = self.gnn1(x, adjacency)
        h = torch.relu(h)
        h = self.gnn2(h, adjacency)
        return F.log_softmax(h, dim=1)

# ==========================================
# 3. HUẤN LUYỆN VÀ ĐÁNH GIÁ (TRAINING & EVAL)
# ==========================================
def train_and_test(model, data, adjacency, model_name, epochs=100, lr=0.01):
    print(f"\n--- Đang huấn luyện mô hình: {model_name} ---")
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    
    test_accuracies = []

    for epoch in range(epochs):
        # --- Training ---
        model.train()
        optimizer.zero_grad()
        out = model(data.x, adjacency)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        # --- Evaluation ---
        model.eval()
        with torch.no_grad():
            out = model(data.x, adjacency)
            pred = out.argmax(dim=1)
            
            # Tính độ chính xác trên tập Test
            test_correct = pred[data.test_mask] == data.y[data.test_mask]
            test_acc = int(test_correct.sum()) / int(data.test_mask.sum())
            test_accuracies.append(test_acc)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:03d}: Test Acc = {test_acc:.4f}")
        
    return test_accuracies, test_acc

# ==========================================
# 4. CHƯƠNG TRÌNH CHÍNH (MAIN)
# ==========================================
if __name__ == "__main__":
    # 1. Load Data
    dataset, data = load_data()
    
    # 2. Preprocessing (Tạo ma trận kề và thêm Self-loops)
    print("\n--- 2. Tiền xử lý dữ liệu ---")
    print("Đang chuyển đổi danh sách cạnh sang ma trận kề...")
    adjacency = to_dense_adj(data.edge_index)[0]
    
    print("Đang thêm vòng tự khép (Self-loops)...")
    adjacency += torch.eye(len(adjacency)) # A_tilde = A + I
    
    # Chuyển sang dạng ma trận thưa (sparse) để tiết kiệm bộ nhớ và tăng tốc tính toán
    adjacency = adjacency.to_sparse() 

    # 3. Chạy mô hình MLP
    mlp_model = MLP(dataset.num_features, 16, dataset.num_classes)
    mlp_test_acc_hist, mlp_final_acc = train_and_test(mlp_model, data, adjacency, "MLP")
    
    # 4. Chạy mô hình Vanilla GNN
    gnn_model = VanillaGNN(dataset.num_features, 16, dataset.num_classes)
    gnn_test_acc_hist, gnn_final_acc = train_and_test(gnn_model, data, adjacency, "Vanilla GNN")

    print("\n" + "="*30)
    print("KẾT QUẢ CUỐI CÙNG (TEST SET)")
    print("="*30)
    print(f"MLP Accuracy:         {mlp_final_acc*100:.2f}%")
    print(f"Vanilla GNN Accuracy: {gnn_final_acc*100:.2f}%")
    print("="*30)

    # 5. Trực quan hóa kết quả (Vẽ biểu đồ)
    print("\n--- 5. Đang vẽ biểu đồ so sánh... ---")
    epochs = range(1, 101)
    
    plt.figure(figsize=(14, 6))
    
    # Biểu đồ 1: Quá trình huấn luyện (Test Accuracy qua các epochs)
    plt.subplot(1, 2, 1)
    plt.plot(epochs, mlp_test_acc_hist, label='MLP (Chỉ đặc trưng)', linestyle='--', color='orange')
    plt.plot(epochs, gnn_test_acc_hist, label='Vanilla GNN (Đặc trưng + Cấu trúc)', linewidth=2, color='blue')
    plt.xlabel('Epochs')
    plt.ylabel('Độ chính xác (Accuracy)')
    plt.title('Diễn biến độ chính xác trên tập Test')
    plt.legend()
    
    # Biểu đồ 2: So sánh kết quả cuối cùng (Bar Chart)
    plt.subplot(1, 2, 2)
    models = ['MLP', 'Vanilla GNN']
    accuracies = [mlp_final_acc * 100, gnn_final_acc * 100]
    bars = plt.bar(models, accuracies, color=['orange', 'blue'], alpha=0.7)
    plt.ylabel('Độ chính xác (%)')
    plt.title('So sánh hiệu suất cuối cùng')
    plt.ylim(0, 100)
    
    # Hiển thị số trên cột
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval:.2f}%', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    
    # Lưu ảnh
    img_name = 'so_sanh_ket_qua_cora.png'
    plt.savefig(img_name)
    print(f"Đã lưu biểu đồ vào file '{img_name}'")
    
    # Hiển thị (nếu chạy trên môi trường có màn hình)
    try:
        plt.show()
    except:
        pass