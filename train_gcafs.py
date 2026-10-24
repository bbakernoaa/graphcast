"""Command-line training entry point for GCAFS forecast models.

The configuration YAML controls data splits, model dimensions, loss settings,
optimization, optional MPI execution, validation cadence, and checkpoint paths.
Input Zarr data must already satisfy the strict preparation contract.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from graphcast import gcafs, gcafs_data, gcafs_losses, gcafs_training, graphcast


def main():
  """Load configuration, train the model, validate, and save checkpoints.

  Raises:
    ValueError: If the train/validation split is empty or a configured training
      frequency is invalid.
  """
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--config', required=True)
  args = parser.parse_args()
  with open(args.config) as stream:
    config = yaml.safe_load(stream)
  comm, rank, size = None, 0, 1
  if config.get('mpi', False):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
  task = gcafs.make_task(**config['task'])
  dataset = gcafs_data.add_clock_features(xr.open_zarr(config['data']))
  gcafs_data.validate_dataset(dataset, task)
  split = np.datetime64(config['validation_start'])
  train = dataset.isel(init=np.flatnonzero(dataset.init.values < split))
  valid = dataset.isel(init=np.flatnonzero(dataset.init.values >= split))
  if not train.sizes['init'] or not valid.sizes['init']:
    raise ValueError('Need initialization dates on both sides of validation_start')
  stats = gcafs_data.normalization_statistics(train, task, config.get('mass_floor_kg', 1.0))
  sampler_args = dict(task=task, steps=config.get('rollout_steps', 1), batch_size=config.get('batch_size', 1), seed=config.get('seed', 0))
  training = gcafs_data.CycleSampler(train, **sampler_args, rank=rank, size=size)
  validation = gcafs_data.CycleSampler(valid, **sampler_args)
  model = graphcast.ModelConfig(**config['model'])
  loss = gcafs_losses.LossConfig(**config.get('loss', {}))
  optimizer = {'learning_rate': config.get('learning_rate', 1e-4), 'weight_decay': config.get('weight_decay', 1e-4)}
  metadata = gcafs_training.checkpoint_metadata(model, task, stats, loss, dataset, optimizer)
  metadata['sampling'] = dict(rollout_steps=sampler_args['steps'], batch_size=sampler_args['batch_size'], seed=sampler_args['seed'], size=size,
                              training_initializations=train.init.values.astype(str).tolist(),
                              validation_initializations=valid.init.values.astype(str).tolist())
  trainer = gcafs_training.Trainer(model, task, stats, loss, metadata, training.sample([0]), **optimizer, seed=config.get('seed', 0))
  checkpoint = Path(config.get('checkpoint', 'gcafs_checkpoint.pkl'))
  # Give each rank its own checkpoint because each rank has a distinct sampler
  # RNG stream, while train_step synchronizes model gradients across ranks.
  if size > 1:
    checkpoint = checkpoint.with_name(checkpoint.stem + f'.rank{rank}' + checkpoint.suffix)
  if config.get('resume', False):
    trainer.restore(checkpoint, training)
  frequency = config.get('validation_frequency', 100)
  checkpoint_frequency = config.get('checkpoint_frequency', frequency)
  if min(frequency, checkpoint_frequency) < 1:
    raise ValueError('Frequencies must be positive')
  if rank == 0:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint.parent/'gcafs_run.json', 'w') as stream:
      json.dump(metadata, stream, indent=2)
  while trainer.step < config['steps']:
    diagnostics = trainer.train_step(training.generate(), comm)
    if rank == 0:
      print(json.dumps(dict(step=trainer.step, split='train', **diagnostics)), flush=True)
    if trainer.step % frequency == 0 or trainer.step == config['steps']:
      if rank == 0:
        totals, count = {}, 0
        for batch in validation.batches():
          values = trainer.evaluate(batch)
          n = batch[1].sizes['batch']
          count += n
          for name, value in values.items():
            totals[name] = totals.get(name, 0) + n*value
        print(json.dumps(dict(step=trainer.step, split='validation', **{k: v/count for k,v in totals.items()})), flush=True)
    if trainer.step % checkpoint_frequency == 0 or trainer.step == config['steps']:
      trainer.save(checkpoint, training)
    if comm is not None:
      comm.Barrier()


if __name__ == '__main__':
  main()
