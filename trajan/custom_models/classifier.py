import deeplay as dl
import lightning as L
import torch


class VideoGraphClassifier(dl.CategoricalClassifier):
    """CategoricalClassifier adapted for (graph, imgs) batches."""

    def forward(self, graph, imgs):
        return self.model(graph, imgs)

    def training_step(self, batch, _):
        graph, imgs = batch
        self._current_batch_size = graph.num_graphs
        y_hat = self(graph, imgs)
        loss = self.compute_loss(y_hat, graph.y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log_metrics("train", y_hat, graph.y, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, _):
        graph, imgs = batch
        self._current_batch_size = graph.num_graphs
        y_hat = self(graph, imgs)
        loss = self.compute_loss(y_hat, graph.y)
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log_metrics("val", y_hat, graph.y, on_step=True, on_epoch=True, prog_bar=True, logger=True)
