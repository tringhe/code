import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_dense_adj
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Cấu hình hiển thị
sns.set_theme(style="whitegrid")
torch.manual_seed(0) # Đặt seed để kết quả ổn định

# ==========================================
# 1. HÀM HỖ TRỢ (HELPER FUNCTIONS)
# ==========================================
def load_data():
    print("--- 1. Đang tải bộ dữ liệu Cora... ---")
    dataset = Planetoid(root='.', name='Cora')
    data = dataset[0]
    print(f"Nodes: {data.num_nodes} | Edges: {data.num_edges}")
    print(f"Features: {dataset.num_features} | Classes: {dataset.num_classes}")
    return dataset, data

def accuracy(y_pred, y_true):
    """Hàm tính độ chính xác"""
    return torch.sum(y_pred == y_true) / len(y_true)

# ==========================================
# 2. ĐỊNH NGHĨA MÔ HÌNH (CÓ FIT & TEST BÊN TRONG)
# ==========================================

# --- MÔ HÌNH 1: MLP ---
class MLP(torch.nn.Module):
    def __init__(self, dim_in, dim_h, dim_out):
        super().__init__()
        self.linear1 = Linear(dim_in, dim_h)
        self.linear2 = Linear(dim_h, dim_out)

    def forward(self, x):
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.linear2(x)
        return F.log_softmax(x, dim=1)

    def fit(self, data, epochs=100, lr=0.01):
        """Hàm huấn luyện nằm ngay trong Class"""
        print(f"\n[MLP] Bắt đầu huấn luyện {epochs} epochs...")
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=5e-4)
        
        acc_history = [] # Lưu lịch sử để vẽ biểu đồ

        self.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            out = self(data.x)
            loss = criterion(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()

            # Ghi lại kết quả test sau mỗi epoch để vẽ biểu đồ
            acc = self.test(data)
            acc_history.append(acc)
            
            if (epoch + 1) % 20 == 0:
                print(f'Epoch {epoch+1:03d} | Loss: {loss:.4f} | Test Acc: {acc*100:.2f}%')
        
        return acc_history

    @torch.no_grad()
    def test(self, data):
        """Hàm kiểm tra nằm ngay trong Class"""
        self.eval()
        out = self(data.x)
        pred = out.argmax(dim=1)
        acc = accuracy(pred[data.test_mask], data.y[data.test_mask])
        return acc.item()

# --- MÔ HÌNH 2: VANILLA GNN ---
class VanillaGNNLayer(torch.nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.linear = Linear(dim_in, dim_out, bias=False)

    def forward(self, x, adjacency):
        x = self.linear(x)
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

    def fit(self, data, adjacency, epochs=100, lr=0.01):
        """Hàm huấn luyện nhận thêm ma trận kề"""
        print(f"\n[Vanilla GNN] Bắt đầu huấn luyện {epochs} epochs...")
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=5e-4)
        
        acc_history = []

        self.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            out = self(data.x, adjacency)
            loss = criterion(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()

            acc = self.test(data, adjacency)
            acc_history.append(acc)

            if (epoch + 1) % 20 == 0:
                print(f'Epoch {epoch+1:03d} | Loss: {loss:.4f} | Test Acc: {acc*100:.2f}%')
        
        return acc_history

    @torch.no_grad()
    def test(self, data, adjacency):
        self.eval()
        out = self(data.x, adjacency)
        pred = out.argmax(dim=1)
        acc = accuracy(pred[data.test_mask], data.y[data.test_mask])
        return acc.item()

# ==========================================
# 3. CHƯƠNG TRÌNH CHÍNH (MAIN)
# ==========================================
if __name__ == "__main__":
    # 1. Load Data
    dataset, data = load_data()
    
    # 2. Xử lý ma trận kề cho GNN
    print("\n--- 2. Tiền xử lý dữ liệu ---")
    adjacency = to_dense_adj(data.edge_index)[0]
    adjacency += torch.eye(len(adjacency)) # Thêm self-loops
    sparse_adj = adjacency.to_sparse()

    # 3. Chạy MLP
    # Cách gọi mới: model.fit() thay vì train_and_test()
    mlp = MLP(dataset.num_features, 16, dataset.num_classes)
    mlp_hist = mlp.fit(data, epochs=100)
    mlp_final_acc = mlp.test(data)

    # 4. Chạy Vanilla GNN
    gnn = VanillaGNN(dataset.num_features, 16, dataset.num_classes)
    gnn_hist = gnn.fit(data, sparse_adj, epochs=100)
    gnn_final_acc = gnn.test(data, sparse_adj)

    # 5. Kết quả
    print("\n" + "="*30)
    print("KẾT QUẢ CUỐI CÙNG (TEST SET)")
    print("="*30)
    print(f"MLP Accuracy:         {mlp_final_acc*100:.2f}%")
    print(f"Vanilla GNN Accuracy: {gnn_final_acc*100:.2f}%")
    print("="*30)

    # 6. Vẽ biểu đồ (Giữ nguyên logic của bạn)
    print("\n--- 5. Đang vẽ biểu đồ so sánh... ---")
    epochs_range = range(1, 101)
    
    plt.figure(figsize=(14, 6))
    
    # Biểu đồ đường
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, mlp_hist, label='MLP', linestyle='--', color='orange')
    plt.plot(epochs_range, gnn_hist, label='Vanilla GNN', linewidth=2, color='blue')
    plt.xlabel('Epochs')
    plt.ylabel('Test Accuracy')
    plt.title('Quá trình học trên tập Test')
    plt.legend()
    
    # Biểu đồ cột
    plt.subplot(1, 2, 2)
    models = ['MLP', 'Vanilla GNN']
    accs = [mlp_final_acc * 100, gnn_final_acc * 100]
    bars = plt.bar(models, accs, color=['orange', 'blue'], alpha=0.7)
    plt.ylabel('Độ chính xác (%)')
    plt.title('So sánh kết quả cuối cùng')
    plt.ylim(0, 100)
    
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, h + 1, f'{h:.2f}%', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('so_sanh_ket_qua_cora.png')
    print("Đã lưu biểu đồ vào file 'so_sanh_ket_qua_cora.png'")
    
    try: plt.show()
    except: pass