export interface MetricsData {
  accuracy: number;
  f1_score: number;
  precision: number;
  recall: number;
  specificity: number;
  auc_roc: number;
  average_precision: number;
  confusion_matrix: number[][];
  test_samples: number;
  train_samples: number;
  architecture: string;
  approach: string;
  features: string;
}
