"""
Fix LSTM model: Rebuild with Keras 3 and transfer weights manually.
"""
import zipfile, json, io, numpy as np
import h5py, tensorflow as tf
from tensorflow import keras

src = 'data/processed/lstm_model_new.keras'
out = 'data/processed/lstm_model_fixed.keras'

print("Step 1: Reading weights from original model...")
with zipfile.ZipFile(src, 'r') as z:
    config = json.loads(z.read('config.json').decode('utf-8'))
    weights_bytes = z.read('model.weights.h5')

weights_list = []
def extract(h5obj, path=''):
    for key in h5obj.keys():
        item = h5obj[key]
        if isinstance(item, h5py.Dataset):
            weights_list.append((path + key, item[()]))
        else:
            extract(item, path + key + '/')

with h5py.File(io.BytesIO(weights_bytes), 'r') as f:
    extract(f)

print(f"Found {len(weights_list)} weight arrays")

# Safe get by substring match — returns None if not found
def get(key):
    key = key.replace('\\', '/').replace('/', '\\')
    for name, w in weights_list:
        if key.replace('\\','/') in name.replace('\\','/'):
            return w
    return None

# Get dropout rates from config
layers_cfg = config['config']['layers']
dropouts = [l['config']['rate'] for l in layers_cfg if l['class_name'] == 'Dropout']
d1 = dropouts[0] if len(dropouts) > 0 else 0.2
d2 = dropouts[1] if len(dropouts) > 1 else 0.2

print(f"\nStep 2: Building fresh model (dropout: {d1}, {d2})...")

model = keras.Sequential([
    keras.layers.Input(shape=(24, 29)),
    keras.layers.LSTM(64, return_sequences=True),
    keras.layers.Dropout(d1),
    keras.layers.LSTM(32),
    keras.layers.Dropout(d2),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1),
])
model.compile(optimizer='adam', loss='mse')
print("Model built successfully!")

print("\nStep 3: Assigning weights...")

# Pull weights by known path substrings
lstm1_kernel    = get('lstm/cell/vars/0')
lstm1_recurrent = get('lstm/cell/vars/1')
lstm1_bias      = get('lstm/cell/vars/2')
lstm2_kernel    = get('lstm_2/cell/vars/0')
lstm2_recurrent = get('lstm_2/cell/vars/1')
lstm2_bias      = get('lstm_2/cell/vars/2')
dense1_kernel   = get('dense/vars/0')
dense1_bias     = get('dense/vars/1')
dense2_kernel   = get('dense_2/vars/0')
dense2_bias     = get('dense_2/vars/1')

ordered = [
    lstm1_kernel, lstm1_recurrent, lstm1_bias,      # LSTM 1
    lstm2_kernel, lstm2_recurrent, lstm2_bias,      # LSTM 2
    dense1_kernel, dense1_bias,                     # Dense 16
    dense2_kernel, dense2_bias,                     # Dense 1
]

print(f"Model weights: {len(model.weights)}, Prepared: {sum(1 for w in ordered if w is not None)}")

for i, (mw, fw) in enumerate(zip(model.weights, ordered)):
    if fw is not None:
        mw.assign(fw)
        print(f"  ✓ Weight {i}: {fw.shape}")
    else:
        print(f"  ! Weight {i}: not found — skipping")

print("\nStep 4: Saving fixed model...")
model.save(out)
print(f"✓ Saved: {out}")

test = np.zeros((1, 24, 29))
pred = model.predict(test, verbose=0)
print(f"✓ Test prediction: {pred[0][0]:.4f} kW")
print("\n🎉 Done! Now run: python app.py")