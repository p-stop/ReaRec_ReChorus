from models.sequential.ReaRecERL import ReaRecERL


class SASRecCE(ReaRecERL):
    """Exactly the ERL backbone with zero latent steps and no auxiliary loss."""
    supports_reasoning = False
