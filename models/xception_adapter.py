
import torch
import numpy as np


class XceptionDetector:

    def __init__(
        self,
        model,
        transform,
        device="cuda"
    ):
        self.model = model
        self.transform = transform
        self.device = device

        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def predict_frame(self, face_image):
        """
        Input:
            face_image = RGB numpy image

        Output:
            fake_probability
        """

        image = self.transform(face_image)

        if image.ndim == 3:
            image = image.unsqueeze(0)

        image = image.to(self.device)

        output = self.model(image)

        # Binary classifier handling
        if output.shape[-1] == 1:

            probability = torch.sigmoid(
                output
            ).item()

        else:

            probability = torch.softmax(
                output,
                dim=1
            )[0, 1].item()

        return float(probability)

    def predict_frames(
        self,
        faces
    ):

        scores = []

        for face in faces:

            score = self.predict_frame(face)

            scores.append(score)

        return np.array(scores)


xception_model = YOUR_EXISTING_XCEPTION_MODEL
xception_transform = YOUR_EXISTING_TRANSFORM

xception_detector = XceptionDetector(
    model=xception_model,
    transform=xception_transform,
    device="cuda"
)