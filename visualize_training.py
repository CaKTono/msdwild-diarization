#!/usr/bin/env python3
"""
Training Progress Visualization for Diarization Models
Parses ESPnet training logs and generates comparison plots.

Usage:
    python3 visualize_training.py --output_dir plots/
"""

import re
import argparse
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# Default log files
DEFAULT_LOGS = {
    'MSDWild fair_eda': 'exp/diar_fair_eda/train.log',
    'MSDWild full_eda': 'exp/diar_full_eda/train.log',
    'MSDWild librimix_eda': 'exp/diar_librimix_eda/train.log',
    'LibriMix adapt': '/home/zhouzhencheng/storage/espnet/egs2/librimix/diar1/exp_adapt/diar_train_diar_eda_adapt_raw/train.log',
}

def parse_log(log_path):
    """Parse ESPnet training log and extract epoch-level metrics."""
    metrics = {
        'epoch': [],
        'train_loss': [],
        'train_der': [],
        'train_acc': [],
        'valid_loss': [],
        'valid_der': [],
        'valid_acc': [],
    }
    
    # Pattern to match epoch results line
    pattern = r'(\d+)epoch results:.*?\[train\](.*?)\[valid\](.*?)(?:\[att_plot\]|$)'
    
    # Patterns for individual metrics
    metric_patterns = {
        'loss': r'loss=([0-9.]+(?:e[+-]?[0-9]+)?)',
        'der': r'\bder=([0-9.]+(?:e[+-]?[0-9]+)?)',
        'acc': r'\bacc=([0-9.]+(?:e[+-]?[0-9]+)?)',
    }
    
    try:
        with open(log_path, 'r') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"Warning: Log file not found: {log_path}")
        return None
    
    # Find all epoch results
    matches = re.findall(pattern, content, re.DOTALL)
    
    for epoch_str, train_section, valid_section in matches:
        epoch = int(epoch_str)
        
        # Extract train metrics
        train_metrics = {}
        for name, pat in metric_patterns.items():
            match = re.search(pat, train_section)
            train_metrics[name] = float(match.group(1)) if match else None
        
        # Extract valid metrics
        valid_metrics = {}
        for name, pat in metric_patterns.items():
            match = re.search(pat, valid_section)
            valid_metrics[name] = float(match.group(1)) if match else None
        
        # Only add if we have valid data
        if train_metrics['loss'] is not None and valid_metrics['loss'] is not None:
            metrics['epoch'].append(epoch)
            metrics['train_loss'].append(train_metrics['loss'])
            metrics['train_der'].append(train_metrics['der'])
            metrics['train_acc'].append(train_metrics['acc'])
            metrics['valid_loss'].append(valid_metrics['loss'])
            metrics['valid_der'].append(valid_metrics['der'])
            metrics['valid_acc'].append(valid_metrics['acc'])
    
    return metrics if metrics['epoch'] else None


def plot_metric(all_metrics, metric_name, ylabel, title, output_path, log_scale=False):
    """Create a comparison plot for a single metric."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    # Plot training metric
    ax1 = axes[0]
    for idx, (name, metrics) in enumerate(all_metrics.items()):
        if metrics is not None and f'train_{metric_name}' in metrics:
            epochs = metrics['epoch']
            values = metrics[f'train_{metric_name}']
            if values[0] is not None:
                ax1.plot(epochs, values, label=name, color=colors[idx % len(colors)], linewidth=1.5)
    
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel(ylabel, fontsize=11)
    ax1.set_title(f'Training {title}', fontsize=12)
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    if log_scale:
        ax1.set_yscale('log')
    
    # Plot validation metric
    ax2 = axes[1]
    for idx, (name, metrics) in enumerate(all_metrics.items()):
        if metrics is not None and f'valid_{metric_name}' in metrics:
            epochs = metrics['epoch']
            values = metrics[f'valid_{metric_name}']
            if values[0] is not None:
                ax2.plot(epochs, values, label=name, color=colors[idx % len(colors)], linewidth=1.5)
    
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel(ylabel, fontsize=11)
    ax2.set_title(f'Validation {title}', fontsize=12)
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)
    if log_scale:
        ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_combined_loss(all_metrics, output_path):
    """Create a combined train/valid loss comparison plot."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for idx, (name, metrics) in enumerate(all_metrics.items()):
        if metrics is not None:
            epochs = metrics['epoch']
            color = colors[idx % len(colors)]
            
            # Plot training loss (solid line)
            if metrics['train_loss'][0] is not None:
                ax.plot(epochs, metrics['train_loss'], 
                       label=f'{name} (train)', color=color, linewidth=1.5, linestyle='-')
            
            # Plot validation loss (dashed line)
            if metrics['valid_loss'][0] is not None:
                ax.plot(epochs, metrics['valid_loss'], 
                       label=f'{name} (valid)', color=color, linewidth=1.5, linestyle='--')
    
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.set_title('Training and Validation Loss Comparison', fontsize=12)
    ax.legend(loc='upper right', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def print_summary(all_metrics):
    """Print summary statistics for all models."""
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    
    for name, metrics in all_metrics.items():
        if metrics is None:
            print(f"\n{name}: No data available")
            continue
        
        print(f"\n{name}:")
        print(f"  Epochs trained: {len(metrics['epoch'])} (1-{max(metrics['epoch'])})")
        
        # Best validation metrics
        if metrics['valid_loss'] and metrics['valid_loss'][0] is not None:
            best_loss_idx = metrics['valid_loss'].index(min(metrics['valid_loss']))
            print(f"  Best valid loss: {metrics['valid_loss'][best_loss_idx]:.4f} (epoch {metrics['epoch'][best_loss_idx]})")
        
        if metrics['valid_der'] and metrics['valid_der'][0] is not None:
            best_der_idx = metrics['valid_der'].index(min(metrics['valid_der']))
            print(f"  Best valid DER:  {metrics['valid_der'][best_der_idx]:.4f} (epoch {metrics['epoch'][best_der_idx]})")
        
        if metrics['valid_acc'] and metrics['valid_acc'][0] is not None:
            best_acc_idx = metrics['valid_acc'].index(max(metrics['valid_acc']))
            print(f"  Best valid acc:  {metrics['valid_acc'][best_acc_idx]:.4f} (epoch {metrics['epoch'][best_acc_idx]})")
        
        # Final metrics
        print(f"  Final (epoch {metrics['epoch'][-1]}):")
        if metrics['train_loss'][-1] is not None:
            print(f"    Train loss: {metrics['train_loss'][-1]:.4f}, Valid loss: {metrics['valid_loss'][-1]:.4f}")
        if metrics['train_der'][-1] is not None:
            print(f"    Train DER:  {metrics['train_der'][-1]:.4f}, Valid DER:  {metrics['valid_der'][-1]:.4f}")
        if metrics['train_acc'][-1] is not None:
            print(f"    Train acc:  {metrics['train_acc'][-1]:.4f}, Valid acc:  {metrics['valid_acc'][-1]:.4f}")
    
    print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(description='Visualize diarization training progress')
    parser.add_argument('--logs', nargs='*', help='Log files to process (format: name:path or just path)')
    parser.add_argument('--output_dir', default='plots', help='Output directory for plots')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Determine which logs to process
    if args.logs:
        log_dict = {}
        for log_spec in args.logs:
            if ':' in log_spec and not log_spec.startswith('/'):
                name, path = log_spec.split(':', 1)
            else:
                path = log_spec
                name = os.path.basename(os.path.dirname(path))
            log_dict[name] = path
    else:
        log_dict = DEFAULT_LOGS
    
    print("Parsing training logs...")
    print("-" * 40)
    
    # Parse all logs
    all_metrics = {}
    for name, path in log_dict.items():
        print(f"Processing: {name}")
        print(f"  Path: {path}")
        metrics = parse_log(path)
        all_metrics[name] = metrics
        if metrics:
            print(f"  Found {len(metrics['epoch'])} epochs")
        else:
            print(f"  No data found")
    
    # Print summary
    print_summary(all_metrics)
    
    # Generate plots
    print("\nGenerating plots...")
    
    # Loss comparison (train and valid side by side)
    plot_metric(all_metrics, 'loss', 'Loss', 'Loss',
                os.path.join(args.output_dir, 'loss_comparison.png'), log_scale=True)
    
    # DER comparison
    plot_metric(all_metrics, 'der', 'DER', 'Diarization Error Rate',
                os.path.join(args.output_dir, 'der_comparison.png'))
    
    # Accuracy comparison
    plot_metric(all_metrics, 'acc', 'Accuracy', 'Accuracy',
                os.path.join(args.output_dir, 'accuracy_comparison.png'))
    
    # Combined loss plot
    plot_combined_loss(all_metrics, os.path.join(args.output_dir, 'loss_combined.png'))
    
    print(f"\nAll plots saved to: {args.output_dir}/")


if __name__ == '__main__':
    main()
