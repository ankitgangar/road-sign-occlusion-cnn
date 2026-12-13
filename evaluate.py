"""Evaluate on the untouched official test split and its synthetic variants."""
import json
import numpy as np
from tensorflow import keras
from sklearn.metrics import accuracy_score, precision_score, recall_score, ConfusionMatrixDisplay
from data_preprocessing import OUT, SEED, load_test, augment, plt

def main():
    model = keras.models.load_model(OUT / 'road_sign_model.keras')
    images, labels = load_test()
    x, y = augment(images, labels, SEED+2)
    predictions = model.predict(x, batch_size=32)
    sign = predictions['sign'].argmax(axis=1)
    occ = (predictions['occlusion'].ravel() >= 0.5).astype(int)
    actual = y['occlusion'].ravel().astype(int)
    metrics = {'sign_accuracy': accuracy_score(y['sign'], sign),
               'occlusion_accuracy': accuracy_score(actual, occ),
               'occlusion_precision': precision_score(actual, occ, zero_division=0),
               'occlusion_recall': recall_score(actual, occ, zero_division=0)}
    text = json.dumps(metrics, indent=2)
    print(text); (OUT / 'metrics.json').write_text(text)
    ConfusionMatrixDisplay.from_predictions(actual, occ, labels=[0,1], display_labels=['Not occluded', 'Occluded'], cmap='Blues')
    plt.tight_layout(); plt.savefig(OUT / 'confusion_matrix.png'); plt.close()
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(images), 4, replace=False)
    for ax, i in zip(axes.flat, np.concatenate([indices, indices+len(images)])):
        ax.imshow(x[i]); ax.set_title(f'Sign ID: {sign[i]} (true {y["sign"][i]})\n'+('Occluded' if occ[i] else 'Not occluded')+f' (true {actual[i]})'); ax.axis('off')
    fig.tight_layout(); fig.savefig(OUT / 'sample_predictions.png'); plt.close(fig)
    print('Results saved in outputs/')

if __name__ == '__main__':
    main()
