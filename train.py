"""Train and save the model and learning curves."""
import tensorflow as tf
import matplotlib.pyplot as plt
from data_preprocessing import OUT, SEED, load_originals, augment, save_examples
from model import build_model

def main():
    tf.keras.utils.set_random_seed(SEED)
    OUT.mkdir(exist_ok=True)
    x_train, x_val, y_train, y_val = load_originals()
    print(f'Original training: {len(x_train)}, validation: {len(x_val)}')
    save_examples(x_train)
    train_x, train_y = augment(x_train, y_train, SEED)
    val_x, val_y = augment(x_val, y_val, SEED+1)
    del x_train, x_val
    model = build_model()
    model.summary()
    history = model.fit(train_x, train_y, validation_data=(val_x, val_y), batch_size=32, epochs=10, shuffle=True)
    model.save(OUT / 'road_sign_model.keras')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, title in zip(axes, ['loss', 'sign_accuracy', 'occlusion_accuracy'], ['Total loss', 'Sign accuracy', 'Occlusion accuracy']):
        ax.plot(history.history[key], label='Training')
        ax.plot(history.history['val_'+key], label='Validation')
        ax.set(title=title, xlabel='Epoch'); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / 'training_curves.png'); plt.close(fig)

if __name__ == '__main__':
    main()
