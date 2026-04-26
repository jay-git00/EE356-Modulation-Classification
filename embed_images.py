import base64

def to_b64(path):
    with open(path, 'rb') as f:
        return 'data:image/png;base64,' + base64.b64encode(f.read()).decode()

acc = to_b64(r'c:\Users\DILEEP\.antigravity\DSA\EE356_Project\results\accuracy_vs_snr_combined.png')
cm_lstm = to_b64(r'c:\Users\DILEEP\.antigravity\DSA\EE356_Project\results\confusion_matrix_CNN_LSTM.png')
cm_cnn = to_b64(r'c:\Users\DILEEP\.antigravity\DSA\EE356_Project\results\confusion_matrix_BaselineCNN.png')
cm_resnet = to_b64(r'c:\Users\DILEEP\.antigravity\DSA\EE356_Project\results\confusion_matrix_ResNet1D.png')
tc = to_b64(r'c:\Users\DILEEP\.antigravity\DSA\EE356_Project\results\training_curves_combined.png')

html = open(r'c:\Users\DILEEP\.antigravity\DSA\EE356_Project\presentation.html', 'r', encoding='utf-8').read()
html = html.replace('src="results/accuracy_vs_snr.png"', f'src="{acc}"')
html = html.replace('src="results/confusion_matrix_CNN_LSTM.png"', f'src="{cm_lstm}"')
html = html.replace('src="results/confusion_matrix_BaselineCNN.png"', f'src="{cm_cnn}"')
html = html.replace('src="results/confusion_matrix_ResNet1D.png"', f'src="{cm_resnet}"')
html = html.replace('src="results/training_curves.png"', f'src="{tc}"')

with open(r'c:\Users\DILEEP\.antigravity\DSA\EE356_Project\presentation.html', 'w', encoding='utf-8') as f:
    f.write(html)
print('Done! Images embedded as base64.')
