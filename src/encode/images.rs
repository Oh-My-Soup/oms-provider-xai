//! Choice and encoding of the images that fit into one request.

use std::collections::HashMap;

use oms_contracts::{BlobRef, CanonicalMessage, ContentBlock, MessageRole};
use oms_provider_support::{
    AllowedImageMime, EncodedImageBlock, ImageEncodeError, ImagePayloadResolver,
    MAX_INLINE_IMAGE_BYTES, resolve_and_encode_image_ref_with_limit, validate_image_media_type,
};

use crate::error::XaiError;

/// Maximum number of images in one request (`CS-37`).
///
/// xAI documents no fixed limit, so this only bounds the work for a long session:
/// <https://docs.x.ai/developers/model-capabilities/images/understanding>
pub const XAI_MAX_REQUEST_IMAGES: usize = 100;

/// Maximum base64 size of all images in one request (`CS-37`).
///
/// xAI documents 25 MiB for one image and no limit for a request, so this is the size of a request
/// with one image of the documented maximum:
/// <https://docs.x.ai/developers/model-capabilities/images/understanding>
pub const XAI_MAX_REQUEST_IMAGE_BASE64_BYTES: usize = 25 * 1024 * 1024 / 3 * 4;

/// Position of a message in the plan, and of an image in its content.
type ImageSlot = (usize, usize);

/// Encoded images of a request. An image that is not in here is sent as placeholder text.
#[derive(Debug, Default)]
pub(super) struct RequestImages {
    encoded: HashMap<ImageSlot, EncodedImageBlock>,
}

impl RequestImages {
    /// Encode the images of `messages` from `first_message` on, newest first, within
    /// [`XAI_MAX_REQUEST_IMAGES`] and [`XAI_MAX_REQUEST_IMAGE_BASE64_BYTES`].
    ///
    /// An image that does not fit takes nothing from older images. Integrity failures
    /// ([`ImageEncodeError::NotContentAddressed`] and [`ImageEncodeError::DigestMismatch`]) are
    /// errors (`CS-34`).
    pub(super) fn resolve(
        messages: &[CanonicalMessage],
        first_message: usize,
        resolver: Option<&dyn ImagePayloadResolver>,
    ) -> Result<Self, XaiError> {
        let mut encoded = HashMap::new();
        let Some(resolver) = resolver else {
            return Ok(Self { encoded });
        };

        let mut remaining_base64 = XAI_MAX_REQUEST_IMAGE_BASE64_BYTES;
        for (slot, blob_ref, media_type) in newest_images(messages, first_message) {
            if encoded.len() >= XAI_MAX_REQUEST_IMAGES {
                break;
            }

            let max_bytes = MAX_INLINE_IMAGE_BYTES.min(remaining_base64 / 4 * 3);
            if let Some(image) = encode_image_ref(blob_ref, media_type, resolver, max_bytes)? {
                remaining_base64 = remaining_base64.saturating_sub(image.base64_data().len());
                encoded.insert(slot, image);
            }
        }
        Ok(Self { encoded })
    }

    /// Remove and return the image at `block` of `message`, if it is sent.
    pub(super) fn take(&mut self, message: usize, block: usize) -> Option<EncodedImageBlock> {
        self.encoded.remove(&(message, block))
    }
}

/// Images that the encoders send, newest first.
fn newest_images(
    messages: &[CanonicalMessage],
    first_message: usize,
) -> impl Iterator<Item = (ImageSlot, &BlobRef, &str)> {
    messages
        .iter()
        .enumerate()
        .skip(first_message)
        .rev()
        .filter(|(_, message)| {
            matches!(
                message.role,
                MessageRole::System | MessageRole::Developer | MessageRole::User
            )
        })
        .flat_map(|(message_index, message)| {
            let blocks = message.content.iter().enumerate().rev();
            blocks.filter_map(move |(block_index, block)| match block {
                ContentBlock::ImageRef {
                    blob_ref,
                    media_type,
                } => Some(((message_index, block_index), blob_ref, media_type.as_str())),
                _ => None,
            })
        })
}

/// Load and encode one image of at most `max_bytes`.
///
/// Returns `None` for a media type that xAI does not support (such as `image/gif`) and for a payload
/// that is missing, empty or too large, so that such an image does not block the later turns of the
/// session.
fn encode_image_ref(
    blob_ref: &BlobRef,
    media_type: &str,
    resolver: &dyn ImagePayloadResolver,
    max_bytes: usize,
) -> Result<Option<EncodedImageBlock>, XaiError> {
    if validate_image_media_type(media_type) == Ok(AllowedImageMime::Gif) {
        return Ok(None);
    }

    match resolve_and_encode_image_ref_with_limit(blob_ref, media_type, resolver, max_bytes, None) {
        Ok(image) => Ok(Some(image)),
        Err(
            ImageEncodeError::UnsupportedMediaType { .. }
            | ImageEncodeError::MissingPayload { .. }
            | ImageEncodeError::EmptyPayload { .. }
            | ImageEncodeError::PayloadTooLarge { .. },
        ) => Ok(None),
        Err(
            error @ (ImageEncodeError::NotContentAddressed { .. }
            | ImageEncodeError::DigestMismatch(_)),
        ) => Err(XaiError::ImageEncode(error)),
    }
}
