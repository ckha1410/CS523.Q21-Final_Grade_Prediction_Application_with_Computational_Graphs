from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import io
import base64

app = Flask(__name__)

# ==========================================
# MODEL HỒI QUY TUYẾN TÍNH
# ==========================================
class SimpleLinearRegression:
    def __init__(self):
        np.random.seed(42)
        self.w = np.random.randn(1, 1)
        self.b = np.random.randn(1)
        
    def forward(self, x):
        self.x_cache = np.array(x).reshape(-1, 1)
        self.z1 = np.dot(self.x_cache, self.w)
        return self.z1 + self.b
    
    def compute_loss(self, y_pred, y_true):
        y_true = np.array(y_true).reshape(-1, 1)
        self.N = len(y_true)
        return (1 / self.N) * np.sum((y_pred - y_true) ** 2)
    
    def backward(self, y_pred, y_true):
        y_true = np.array(y_true).reshape(-1, 1)
        dL_dy_pred = (2 / self.N) * (y_pred - y_true)
        db = np.sum(dL_dy_pred, axis=0) 
        dw = np.dot(self.x_cache.T, dL_dy_pred)
        return dw, db
    
    def update_params(self, learning_rate, dw, db):
        self.w -= learning_rate * dw
        self.b -= learning_rate * db

global_state = {
    'model': None,
    'logs': [],
    'losses': [],
    'X_data': None,
    'y_data': None
}

def plot_to_base64():
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight', transparent=True, dpi=120)
    img.seek(0)
    plt.close('all')
    return base64.b64encode(img.getvalue()).decode()

def create_nx_graph(highlight_nodes=[], highlight_edges=[]):
    fig, ax = plt.subplots(figsize=(10, 5))
    G = nx.DiGraph()
    nodes = ['X', 'w', 'b', '(*)', '(+)', 'y_pred', 'y_true', '(-)', '(^2)', 'Mean', 'Loss']
    G.add_nodes_from(nodes)
    
    edges = [
        ('X', '(*)'), ('w', '(*)'),
        ('(*)', '(+)'), ('b', '(+)'),
        ('(+)', 'y_pred'),
        ('y_pred', '(-)'), ('y_true', '(-)'),
        ('(-)', '(^2)'), ('(^2)', 'Mean'), ('Mean', 'Loss')
    ]
    G.add_edges_from(edges)
    
    pos = {
        'X': (0, 3), 'w': (0, 1), 'b': (2, -1),
        '(*)': (2, 2), '(+)': (4, 0),
        'y_pred': (6, 0), 'y_true': (6, -2),
        '(-)': (8, -1), '(^2)': (10, -1),
        'Mean': (11.5, -1), 'Loss': (13, -1)
    }
    
    node_colors = []
    for n in nodes:
        if n in highlight_nodes:
            node_colors.append('#ff4757') # Đỏ nổi bật
        elif n in ['X', 'y_true']:
            node_colors.append('#f3a683')
        elif n in ['w', 'b']:
            node_colors.append('#70a1ff')
        elif n == 'Loss':
            node_colors.append('#ff7f50')
        else:
            node_colors.append('#f1f2f6')
            
    edge_colors = ['#ff4757' if e in highlight_edges else '#bdc3c7' for e in edges]
    edge_widths = [3.5 if e in highlight_edges else 1.5 for e in edges]

    nx.draw(G, pos, ax=ax, with_labels=True, node_size=2000, node_color=node_colors, 
            font_size=11, font_weight='bold', edge_color=edge_colors, width=edge_widths,
            arrows=True, arrowsize=22)
            
    return plot_to_base64()

# ==========================================
# FLASK ROUTES
# ==========================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train', methods=['POST'])
def train():
    lr = float(request.form.get('lr', 0.001))
    epochs = int(request.form.get('epochs', 100))
    data_source = request.form.get('data_source')
    
    try:
        if data_source == 'default':
            df = pd.read_excel('TRAIN2.xlsx')
        else:
            file = request.files['file']
            df = pd.read_excel(file)

        df.dropna(inplace=True) 
            
        y_data = df.iloc[:, 0].values.reshape(-1, 1)
        X_data = df.iloc[:, 1].values.reshape(-1, 1)

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

    model = SimpleLinearRegression()
    losses = []
    logs = []
    
    for epoch in range(epochs):
        y_pred = model.forward(X_data)
        loss = model.compute_loss(y_pred, y_data)
        losses.append(float(loss))
        
        dw, db = model.backward(y_pred, y_data)
        model.update_params(lr, dw, db)
        
        logs.append(f"Epoch {epoch+1}/{epochs} | Loss: {loss:.4f} | w: {model.w[0][0]:.4f} | b: {model.b[0]:.4f}")

    global_state['model'] = model
    global_state['losses'] = losses
    global_state['logs'] = logs
    global_state['X_data'] = X_data
    global_state['y_data'] = y_data

    # Biểu đồ Hồi quy phân tán
    plt.figure(figsize=(6, 4))
    plt.scatter(X_data, y_data, color='#3498db', alpha=0.7, label='Dữ liệu phân tán')
    plt.plot(X_data, model.forward(X_data), color='#e74c3c', linewidth=2.5, label='Đường Hồi quy')
    plt.title("Mô hình Hồi quy Tuyến tính trên Dữ liệu", fontweight='bold')
    plt.xlabel('Điểm giữa kỳ')
    plt.ylabel('Điểm cuối kỳ')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plot_reg = plot_to_base64()

    # Biểu đồ Loss
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, epochs + 1), losses, color='#2ecc71', linewidth=2.5)
    plt.title("Quá trình suy giảm MSE", fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (Mean Squared Error)')
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plot_loss = plot_to_base64()

    return jsonify({
        'success': True,
        'w': float(model.w[0][0]),
        'b': float(model.b[0]),
        'logs': logs,
        'plot_reg': plot_reg,
        'plot_loss': plot_loss
    })

@app.route('/predict', methods=['POST'])
def predict():
    if not global_state['model']:
        return jsonify({'success': False, 'error': 'Bạn cần huấn luyện mô hình để máy học cấu trúc trước!'})
    data = request.get_json()
    x_val = float(data.get('x', 0))
    y_pred = global_state['model'].forward(np.array([[x_val]]))[0][0]
    
    # Dự đoán trả về không được lớn hơn 10 hoặc nhỏ hơn 0
    y_pred = max(0.0, min(10.0, float(y_pred)))
    
    return jsonify({
        'success': True, 
        'y_pred': float(y_pred),
        'formula': f"y = {global_state['model'].w[0][0]:.4f} * {x_val} + ({global_state['model'].b[0]:.4f}) (Đã chuẩn hoá)"
    })

@app.route('/trace', methods=['POST'])
def trace():
    if not global_state['model']:
        return jsonify({'success': False, 'error': 'Vui lòng huấn luyện mô hình trước'})
    
    data = request.get_json()
    x_val = float(data.get('x', 7.0))
    y_true = float(data.get('y', 7.5))
    
    w = float(global_state['model'].w[0][0])
    b = float(global_state['model'].b[0])
    
    z1 = x_val * w
    y_pred = z1 + b
    loss = (y_pred - y_true)**2
    
    dL_dy = 2 * (y_pred - y_true)
    dl_dw = x_val * dL_dy
    dl_db = dL_dy

    # Tạo các frame hoạt ảnh (Highlight flow)
    frames = []
    # Frame 0: Baseline
    frames.append(create_nx_graph([], []))
    # Frame 1: z1 = X * w
    frames.append(create_nx_graph(['X', 'w', '(*)'], [('X', '(*)'), ('w', '(*)')]))
    # Frame 2: y_pred = z1 + b
    frames.append(create_nx_graph(['b', '(*)', '(+)', 'y_pred'], [('(*)', '(+)'), ('b', '(+)'), ('(+)', 'y_pred')]))
    # Frame 3: Loss calculation
    frames.append(create_nx_graph(['y_pred', 'y_true', '(-)', '(^2)', 'Mean', 'Loss'], 
                                   [('y_pred', '(-)'), ('y_true', '(-)'), ('(-)', '(^2)'), ('(^2)', 'Mean'), ('Mean', 'Loss')]))

    return jsonify({
        'success': True,
        'frames': frames,
        'trace': {
            'w': w, 'b': b, 'z1': z1, 'y_pred': y_pred, 'loss': loss,
            'dL_dy': dL_dy, 'dl_dw': dl_dw, 'dl_db': dl_db,
            'x': x_val, 'y': y_true
        }
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
