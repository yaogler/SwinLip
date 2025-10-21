import matplotlib

matplotlib.use('Agg')  # 使用非交互式后端，避免在服务器上出现问题
import matplotlib.pyplot as plt
import numpy as np
import os
import torch


class TrainingPlotter:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # 初始化存储训练指标的列表
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.learning_rates = []
        self.iterations = []

    def update(self, iteration, train_loss, train_acc, lr, val_loss=None, val_acc=None):
        """更新训练指标"""
        self.train_losses.append(train_loss)
        self.train_accuracies.append(train_acc)
        self.learning_rates.append(lr)
        self.iterations.append(iteration)

        if val_loss is not None:
            self.val_losses.append(val_loss)
        if val_acc is not None:
            self.val_accuracies.append(val_acc)

    def plot_training_curves(self, current_epoch=None):
        """绘制训练曲线"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # 绘制训练损失
        ax1.plot(self.iterations, self.train_losses, 'b-', label='Training Loss')
        if self.val_losses:
            val_iterations = self.iterations[:len(self.val_losses)]
            ax1.plot(val_iterations, self.val_losses, 'r-', label='Validation Loss')
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)

        # 绘制训练准确率
        ax2.plot(self.iterations, self.train_accuracies, 'b-', label='Training Accuracy')
        if self.val_accuracies:
            val_iterations = self.iterations[:len(self.val_accuracies)]
            ax2.plot(val_iterations, self.val_accuracies, 'r-', label='Validation Accuracy')
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)

        # 绘制学习率
        ax3.plot(self.iterations, self.learning_rates, 'g-')
        ax3.set_xlabel('Iteration')
        ax3.set_ylabel('Learning Rate')
        ax3.set_title('Learning Rate Schedule')
        ax3.set_yscale('log')
        ax3.grid(True)

        # 绘制损失和准确率的双y轴图
        ax4_twin = ax4.twinx()
        line1 = ax4.plot(self.iterations, self.train_losses, 'b-', label='Training Loss')[0]
        line2 = ax4_twin.plot(self.iterations, self.train_accuracies, 'r-', label='Training Accuracy')[0]
        ax4.set_xlabel('Iteration')
        ax4.set_ylabel('Loss', color='b')
        ax4_twin.set_ylabel('Accuracy', color='r')
        ax4.set_title('Training Loss and Accuracy')
        ax4.legend([line1, line2], ['Loss', 'Accuracy'])
        ax4.grid(True)

        plt.tight_layout()

        # 保存图像
        if current_epoch is not None:
            filename = f'training_curves_epoch_{current_epoch}.png'
        else:
            filename = 'training_curves.png'

        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Training curves saved to: {save_path}")

    def plot_first_iteration(self, iteration, train_loss, train_acc, lr):
        """专门绘制第一次迭代的图表"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # 绘制损失
        ax1.bar(['Iteration 1'], [train_loss], color='skyblue')
        ax1.set_ylabel('Loss')
        ax1.set_title(f'First Iteration Loss: {train_loss:.4f}')

        # 绘制准确率
        ax2.bar(['Iteration 1'], [train_acc], color='lightcoral')
        ax2.set_ylabel('Accuracy')
        ax2.set_title(f'First Iteration Accuracy: {train_acc:.4f}')

        # 在图表上添加额外信息
        plt.suptitle(f'First Training Iteration (LR: {lr:.2e})', fontsize=14)
        plt.tight_layout()

        # 保存图像
        save_path = os.path.join(self.save_dir, 'first_iteration_results.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"First iteration results saved to: {save_path}")

    def save_training_data(self):
        """保存训练数据到文件"""
        data = {
            'iterations': self.iterations,
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'learning_rates': self.learning_rates
        }

        save_path = os.path.join(self.save_dir, 'training_data.pt')
        torch.save(data, save_path)
        print(f"Training data saved to: {save_path}")