"""GRU diagnostics shared by TensorBoard and MLflow."""

import pandas as pd
import numpy as np
from matplotlib import pyplot as plt

import torch

# Scikit-learn imports
from sklearn.pipeline import Pipeline


# Local imports
from utils.config import  ExperimentConfig
from utils.shap import ShapExplainer, log_shap_explanations, create_background_dataset  

SEED = 42 
rng = np.random.default_rng(SEED) 


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# Experiment outputs with SHAP Explanations
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def generate_enhanced_tensorboard_outputs(model, dat, config: ExperimentConfig, writer):
    """
    Generate model diagnostics including SHAP explanations.
    
    Args:
        model: Trained model pipeline
        dat: Original dataset
        config: Experiment configuration
        writer: TensorBoard or MLflow writer
    """
    print("Generating enhanced experiment outputs...")
    youtput = config['data'].output_field
    
    # Training set analysis
    #train = dat.loc[(dat.train_ind_time == 1) & (dat.train_ind == 1) & (dat.train_settled == 1)]
    train = dat
    train_features = train[config['data'].features + ["claim_no"]]
    
    # Generate predictions
    y_pred = model.predict(train)
    
    # Match Make3D's sorted group keys, even for shuffled input claims.
    ids = train["claim_no"].drop_duplicates().sort_values()
    pred_df = pd.DataFrame({"claim_no": ids.to_numpy(), "pred_claims": y_pred})
    train_pred = train.drop(columns="pred_claims", errors="ignore").merge(
        pred_df, on="claim_no", how="left", validate="many_to_one"
    )

    # Feature engineering for analysis
    train_pred["log_pred_claims"] = train_pred["pred_claims"].apply(lambda x: np.log(x+1))
    train_pred["log_actual"] = train_pred[youtput].apply(lambda x: np.log(x+1))
    train_pred["rpt_delay"] = np.ceil(train_pred.notidel).astype(int)
    train_pred["diff"] = train_pred[youtput] - train_pred["pred_claims"]
    train_pred["diffp"] = (train_pred[youtput] - train_pred["pred_claims"]) / train_pred[youtput]
    
    
    # Generate SHAP explanations for final model if enabled
    if config['training'].enable_shap:
        try:
            print("Generating SHAP explanations for trained model...")
            
            # Get the underlying neural network model
            nn_model = model.named_steps['model'].module_
            
            # Transform features through the pipeline (excluding the final model step)  
            pipeline_steps = model.steps[:-1]  # All steps except the model
            feature_pipeline = Pipeline(pipeline_steps)
            X_transformed = feature_pipeline.transform(train_features)
            
            # Convert to tensor
            X_tensor = torch.as_tensor(X_transformed, dtype=torch.float32)
            
            # Create SHAP explainer
            background_data = X_tensor  # Select length-matched references inside ShapExplainer.
            feature_names = config['data'].features
            shap_explainer = ShapExplainer(nn_model, background_data, feature_names)
            
            # Generate SHAP explanations for a sample of training data
            sample_size = min(200, len(X_tensor))
            #sample_indices = np.random.choice(len(X_tensor), sample_size, replace=False)
            sample_indices = rng.choice(len(X_tensor), sample_size, replace=False)
            X_sample = X_tensor[sample_indices]
            
            # Log SHAP explanations to the experiment
            log_shap_explanations(
                writer, shap_explainer, X_sample, epoch=config['training'].nn_iter,  # Use high epoch number for final analysis
                prefix="Final_Model_SHAP", max_samples=sample_size
            )
            
            print("SHAP explanations logged to the experiment successfully!")
            
        except Exception as e:
            print(f"Warning: Failed to generate SHAP explanations: {e}")
    
    return train_pred




def create_actual_vs_expected_plot(data, actual_col, predicted_col, title, 
                                   writer=None, tag=None, max_val=3000000, 
                                   fontsize=15, figsize=(6.4, 4.8)):
    """
    Create an Actual vs Expected scatter plot with diagonal reference line.
    
    Parameters:
    -----------
    data : pd.DataFrame
        DataFrame containing the data to plot
    actual_col : str
        Column name for actual values (x-axis)
    predicted_col : str
        Column name for predicted values (y-axis)
    title : str
        Title for the plot
    writer : experiment writer, optional
        Experiment writer to log the figure
    tag : str, optional
        Tag for experiment logging (required if writer is provided)
    max_val : float, default 3000000
        Maximum value for the diagonal reference line
    fontsize : int, default 15
        Font size for axis labels and title
    figsize : tuple, default (6.4, 4.8)
        Figure size as (width, height)
    
    Returns:
    --------
    fig, ax : matplotlib figure and axes objects
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(data[actual_col], data[predicted_col])
    ax.plot([0, max_val], [0, max_val], 'r-', alpha=0.7)  # Diagonal reference line
    ax.set_xlabel('Actual', fontsize=fontsize)
    ax.set_ylabel('Expected', fontsize=fontsize)
    ax.set_title(title, fontsize=fontsize)
    
    # Log to the experiment if writer and tag provided
    if writer is not None and tag is not None:
        writer.add_figure(tag, fig)
    
    return fig, ax