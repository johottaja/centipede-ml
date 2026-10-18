"""Remote dashboard for durable joint-model training metrics."""
import argparse
import json
from pathlib import Path
import pandas as pd
import streamlit as st


def read_metrics(path):
    """Ignore an in-flight final line; never load model checkpoints to plot curves."""
    rows = []
    if path.exists():
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict) and row.get('type') in ('progress', 'validation'):
                    rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--logdir')
    args = parser.parse_args()
    root = Path(args.logdir or args.output)
    if root.name == 'tensorboard':
        root = root.parent
    st.set_page_config(page_title='Joint latent dynamics', layout='wide')
    st.title('Joint latent dynamics training')
    st.caption('Prediction: latent MSE only. Total objective also includes variance and covariance regularization.')
    selected = st.text_input('Run output directory', str(root))
    paused = st.checkbox('Pause live refresh')
    st.button('Refresh now')

    @st.fragment(run_every=None if paused else '5s')
    def dashboard():
        rows = read_metrics(Path(selected) / 'metrics.jsonl')
        if not rows:
            st.info('Waiting for the first training metrics. You can open this dashboard before training starts.')
            return
        data = pd.DataFrame(rows)
        data['Epoch'] = data['epoch_position'].fillna(data['epoch']) if 'epoch_position' in data else data['epoch']
        latest = rows[-1]
        cols = st.columns(4)
        for col, (label, key) in zip(cols, [('Prediction MSE', 'latent_mse'), ('Total objective', 'loss'),
                                         ('Mean latent std', 'latent_std'), ('Below std target', 'below_target_fraction')]):
            value = latest.get(key)
            col.metric(label, f'{value:.5g}' if value is not None else '—')
        def chart(metric, label):
            available = data.dropna(subset=[metric]).copy()
            available['Split'] = available['type'].map({'progress': 'Training running mean', 'validation': 'Validation'})
            lines = available.pivot_table(index='Epoch', columns='Split', values=metric, aggfunc='last').sort_index()
            st.subheader(label)
            st.line_chart(lines, x_label='Epoch', y_label=metric)
        chart('latent_mse', 'Prediction MSE — training and validation')
        chart('loss', 'Total objective — training and validation')
        col1, col2 = st.columns(2)
        with col1:
            chart('latent_std', 'Latent spread')
        with col2:
            chart('below_target_fraction', 'Fraction of dimensions below variance target')
        held = data[data['type'] == 'validation']
        if not held.empty:
            st.subheader('Held-out autoregressive prediction and baselines')
            names = [name for name in held.columns if name.endswith(('_1', '_5', '_15'))]
            st.dataframe(held[['epoch'] + names], hide_index=True)
        with st.expander('Metrics history'):
            st.dataframe(data.drop(columns=['Epoch']), hide_index=True)
    dashboard()


if __name__ == '__main__':
    main()
