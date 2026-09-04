const chatBox = document.getElementById("chat-box");
const userInput = document.getElementById("user-input");
const sendButton = document.getElementById("send-button");


// Add a message to the chat
function addMessage(text, sender) {
    const message = document.createElement("div");

    message.classList.add("message");

    if (sender === "user") {
        message.classList.add("user-message");
    } else {
        message.classList.add("bot-message");
    }

    message.textContent = text;

    chatBox.appendChild(message);

    // Automatically scroll to the latest message
    chatBox.scrollTop = chatBox.scrollHeight;
}


// Send message
function sendMessage() {

    const message = userInput.value.trim();

    // Do nothing if input is empty
    if (message === "") {
        return;
    }

    // Display user's message
    addMessage(message, "user");

    // Temporary response
    addMessage(
        "I received your message. Llama connection will be added next.",
        "bot"
    );

    // Clear input
    userInput.value = "";

    // Put cursor back in input
    userInput.focus();
}


// Send button
sendButton.addEventListener("click", sendMessage);


// Press Enter to send
userInput.addEventListener("keydown", function(event) {

    if (event.key === "Enter") {
        sendMessage();
    }

});