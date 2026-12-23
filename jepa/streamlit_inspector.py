"""Remote dashboard for Action-Conditioned JEPA training metrics."""
import argparse
import json
from pathlib import Path
import altair as alt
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
    st.set_page_config(page_title='Action-Conditioned JEPA', layout='wide')
    st.title('Action-Conditioned JEPA training')
    st.caption(
        'Patch ViT context encoder · 2D multi-block spatial JEPA · AdaLN action dynamics · '
        'EMA target encoder · reward/value/continuation heads'
    )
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
        config_path = Path(selected) / 'run_config.json'
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        horizon = config.get('horizon')
        vw, cw, target = (config.get(k) for k in ('variance_weight', 'covariance_weight', 'std_target'))
        with st.expander('JEPA architecture, objectives, and metric definitions', expanded=True):
            st.markdown(
                f"**Run configuration:** patch size `{config.get('patch_size', 16)}`; "
                f"embed dim `{config.get('latent_dim', 'unknown')}`; "
                f"encoder depth `{config.get('encoder_depth', 'unknown')}`; "
                f"horizon `{horizon}` steps; mask ratio `{config.get('mask_ratio', 'unknown')}`; "
                f"EMA `{config.get('ema_decay', 'unknown')} → {config.get('ema_decay_end', config.get('ema_decay', 'unknown'))}`; "
                f"weights: spatial `{config.get('spatial_weight', 1.0)}`, var `{vw}`, cov `{cw}`, "
                f"task `{config.get('task_weight', 1.0)}`, std floor `{target}`."
            )
            st.latex(
                r'Z_0=f_\theta(x_t),\quad \hat Z_h=g_\phi(\hat Z_{h-1},a_{t+h-1}),\quad '
                r'Y_h=\operatorname{LN}(\operatorname{sg}(f_{\bar\theta}(x_{t+h})))'
            )
            st.latex(
                r'\mathcal L_{\mathrm{spatial}}=\operatorname{MSE}\!\left('
                r'p_\psi(f_\theta(x_t, M_{\mathrm{ctx}}), M_{\mathrm{tgt}}),\; Y_0[M_{\mathrm{tgt}}]\right)'
            )
            st.latex(
                r'\mathcal L_{\mathrm{train}}=\mathcal L_{\mathrm{temporal}}^{(H)}+'
                r'\lambda_{\mathrm{spatial}}\mathcal L_{\mathrm{spatial}}+'
                r'\lambda_{\mathrm{var}}\mathcal L_{\mathrm{var}}+'
                r'\lambda_{\mathrm{cov}}\mathcal L_{\mathrm{cov}}+'
                r'\lambda_{\mathrm{task}}(\mathcal L_{\mathrm{rew}}+\mathcal L_{\mathrm{cont}}+\mathcal L_{\mathrm{val}})'
            )
            st.markdown(
                'Targets are LayerNorm-normalized EMA patch representations (stop-gradient). '
                'Task heads detach latent tokens so JEPA representations stay purely self-supervised.'
            )

        latest = rows[-1]
        st.caption(
            f"Latest record: {latest['type']} · epoch {latest.get('epoch', 'unknown')}. "
            'All summary statistics below refer to this record’s split.'
        )
        cols = st.columns(4)
        cards = [
            ('Temporal JEPA MSE (H)', 'latent_mse'),
            ('Spatial masked JEPA MSE', 'spatial_mse'),
            ('Mean patch std', 'latent_std'),
            ('Composite loss', 'loss'),
        ]
        for col, (label, key) in zip(cols, cards):
            value = latest.get(key)
            col.metric(label, f'{value:.4f}' if value is not None else '—')

        def chart(metric, label, training_metric=None):
            series = []
            for kind, split, key in [('progress', 'Training', training_metric or metric),
                                     ('validation', 'Validation', metric)]:
                if key not in data:
                    continue
                part = data[data['type'] == kind].dropna(subset=[key])
                series.extend({'Epoch': row['Epoch'], 'Split': split, 'Error': row[key]}
                              for _, row in part.iterrows())
            st.subheader(label)
            if not series:
                st.info('No measurements recorded for this metric yet.')
                return
            base = alt.Chart(pd.DataFrame(series)).encode(
                x=alt.X('Epoch:Q', axis=alt.Axis(format='.2f')),
                y=alt.Y('Error:Q', title=label, axis=alt.Axis(format='.4f')),
                color=alt.Color('Split:N', scale=alt.Scale(
                    domain=['Training', 'Validation'], range=['#3b82f6', '#f97316'])),
                tooltip=[alt.Tooltip('Epoch:Q', format='.2f'), alt.Tooltip('Split:N'),
                         alt.Tooltip('Error:Q', title=label, format='.4f')],
            )
            lines = base.mark_line(strokeWidth=2).encode(
                strokeDash=alt.StrokeDash('Split:N', scale=alt.Scale(
                    domain=['Training', 'Validation'], range=[[1, 0], [6, 3]]), legend=None)
            )
            dots = base.transform_filter(alt.datum.Split == 'Validation').mark_point(
                filled=True, size=75, opacity=1
            )
            st.altair_chart(lines + dots, width='stretch')

        if 'spatial_mse' in data:
            chart('spatial_mse', 'Spatial masked JEPA MSE (2D multi-block patch prediction)')

        st.caption(
            'Autoregressive patch latent MSE against stop-gradient EMA targets, averaged over patches, '
            'dimensions, and valid rollout steps 1…H.'
        )
        for h, frames in [(1, 4), (5, 20), (15, 60)]:
            key = f'latent_mse_{h}'
            training_key = key
            if config.get('horizon') == h and (
                key not in data or data.loc[data['type'] == 'progress', key].dropna().empty
            ):
                training_key = 'latent_mse'
            chart(key, f'Temporal JEPA rollout MSE · steps 1–{h} · through +{frames} game frames', training_key)

        chart('loss', 'Composite loss')

        task_cols = [k for k in ('reward_loss', 'continuation_loss', 'value_loss') if k in data]
        if task_cols:
            st.subheader('Planning readout heads (detached from JEPA backbone)')
            for key, label in [
                ('reward_loss', 'Reward prediction Smooth-L1 loss'),
                ('continuation_loss', 'Survival / continuation BCE loss'),
                ('value_loss', 'Discounted value Smooth-L1 loss'),
            ]:
                if key in data:
                    chart(key, label)

        st.subheader('Anti-collapse regularization & latent spread')
        chart('variance', 'Patch-wise variance hinge penalty')
        chart('covariance', 'Off-diagonal covariance penalty')
        col1, col2 = st.columns(2)
        with col1:
            chart('latent_std', 'Mean batch patch std')
        with col2:
            chart('below_target_fraction', 'Fraction of patch coordinates below std target')

        held = data[data['type'] == 'validation']
        if not held.empty:
            st.subheader('Held-out autoregressive prediction and baselines')
            st.caption(
                'Lower correct-action MSE than persistence and shuffled-action MSE confirms '
                'action-conditioned temporal prediction.'
            )
            names = [name for name in held.columns if name.endswith(('_1', '_5', '_15'))]
            st.dataframe(held[['epoch'] + names].style.format(precision=4), hide_index=True)

        with st.expander('Metrics history'):
            st.dataframe(data.drop(columns=['Epoch']).style.format(precision=4), hide_index=True)

    dashboard()


if __name__ == '__main__':
    main()
